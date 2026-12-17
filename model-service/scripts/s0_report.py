import json
import re
from copy import deepcopy
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from m6_report import audit_group, summary, ratio
from stage3_summarize import quantile, rows


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/S0"
REPORTS = ROOT / "reports"
LOADS = ("10", "20")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def range_stats(values):
    values = [x for x in values if x is not None]
    return {"n": len(values), "mean": mean(values) if values else None,
            "p50": percentile(values, .5), "p95": percentile(values, .95),
            "max": max(values, default=None)}


def percentile(values, q):
    return round(quantile(values, q) * 1000, 4) if values else None


def stage_times(records):
    good = [r for r in records if r["success"]]
    timings = defaultdict(list)
    for row in good:
        send_ms = 1000 * (row["dify_start_monotonic"] - row["start_monotonic"])
        trace = row["trace"]
        timings["external_retrieval_and_request_setup"].append(send_ms)
        timings["vector_gateway"].append(trace.get("vector_ms"))
        timings["context_merge"].append(trace.get("merge_ms"))
        timings["send_to_workflow_event"].append(row["workflow_started_ms"] - send_ms)
        timings["workflow_event_to_first_text"].append(row["workflow_started_to_first_text_ms"])
        timings["client_ttft"].append(row["first_text_ms"])
        elapsed = (row.get("llm_observation") or {}).get("node_elapsed_s")
        timings["dify_llm_node_server"].append(1000 * elapsed if elapsed is not None else None)
        timings["last_text_to_complete"].append(row["complete_ms"] - row["last_text_ms"])
    return {key: range_stats(values) for key, values in timings.items()}


def engine_load(records, file):
    start = min(r["start_monotonic"] for r in records)
    end = max(r["end_monotonic"] for r in records)
    snapshot = [r for r in rows(file) if start <= r["monotonic"] <= end]
    return {k: range_stats([r.get(k) for r in snapshot]) for k in
            ("running", "waiting", "kv_used_fraction", "preemptions_total")}


def failure_counts(records):
    return {name: sum(test(r) for r in records) for name, test in {
        "failed": lambda r: not r["success"], "lost_before_dify": lambda r: not r["sent"],
        "http_429": lambda r: r.get("http_status") == 429,
        "timeout": lambda r: r.get("timed_out", False),
        "oom_reported_by_request": lambda r: "out of memory" in (r.get("failure_reason") or "").lower(),
    }.items()}


def delta(snapshot):
    before = snapshot["celery_before"]["workers"]
    after = snapshot["celery_after"]["workers"]
    if not before or not after or before.keys() != after.keys():
        return None
    names = set().union(*(tasks.keys() for tasks in (*before.values(), *after.values())))
    return {task: change for task in sorted(names) if (change := sum(
        after[worker].get(task, 0) - before[worker].get(task, 0) for worker in before))}


def display(n, places=2):
    return f"{n:.{places}f}" if n is not None else "无"


def central(groups, family, key, statistic):
    numbers = [r[family][key][statistic] for r in groups if key in r[family] and r[family][key][statistic] is not None]
    return median(numbers) if numbers else None


def global_max(groups, family, key):
    return max((r[family][key]["max"] for r in groups if r[family][key]["max"] is not None), default=None)


def main():
    complete = read(RAW / "complete.json")
    assert complete["temporary_keys_removed"]
    cleanup = (ROOT / "raw/s0-cleanup-status.log").read_text()
    assert "enterprise-rag-s0-temp" not in cleanup and "enterprise-semantic-gateway" not in cleanup
    plan = read(RAW / "schedule.json")
    expected = {q["question_id"]: q["question_type"] for q in rows(ROOT / "input/questions-100.jsonl")}
    join_path = RAW / "evidence/server-workflow-join.json"
    joined = read(join_path) if join_path.exists() else {"groups": {}, "clock_check_passed": False}
    correlated = sum(len(g) for g in joined["groups"].values())
    invalid = sum(not item["timing_plausible"] for g in joined["groups"].values() for item in g)
    orders, ids, contexts, details, invalid_engine = {}, set(), defaultdict(set), {}, {}
    for seed, load in plan["seed_and_load"]:
        label = f"seed{seed}-c{load}"
        details[label] = complete["groups"][label]
        stats = details[label]
        invalid_metrics = {k: stats["engine"][k]["mean_ms"] for k in ("ttft", "queue", "prefill", "decode", "itl")
                           if stats["engine"][k]["mean_ms"] is not None and stats["engine"][k]["mean_ms"] < 0}
        if invalid_metrics:
            invalid_engine[label] = invalid_metrics
        folder = RAW / "formal" / label
        order = orders.setdefault(seed, stats["order"])
        reqs = audit_group(folder, expected, order, str(load), stats, ids, contexts)
        queue_log = RAW / "engine-live" / f"{label}.jsonl"
        group = list(reqs.values())
        timing = stage_times(group)
        for key in ("dify_send_to_persisted_workflow_start_ms", "persisted_workflow_start_to_client_event_ms"):
            timing[key] = range_stats([item[key] for item in joined["groups"].get(label, []) if item["timing_plausible"]])
        stats.update(stage_times_ms=timing, model_load=engine_load(group, queue_log),
                     failure_counts=failure_counts(group))
    assert sum(g["requests"] for g in details.values()) == 600 and len(details) == 6
    pooled, diagnosis = {}, {}
    for load in LOADS:
        labels = [name for name in details if name.endswith("-c" + load)]
        groups = [details[name] for name in labels]
        folders = [RAW / "formal" / name for name in labels]
        inputs = [{r["question_id"]: r for r in rows(p / "full/requests.jsonl")} for p in folders]
        cleaned_groups = deepcopy(groups)
        for label, group in zip(labels, cleaned_groups, strict=True):
            for name in invalid_engine.get(label, {}):
                group["engine"][name]["mean_ms"] = None
        pooled[load] = summary(inputs, cleaned_groups, folders)
        pooled[load]["cross_clock_valid_count"] = sum(
            item["timing_plausible"] for label in labels for item in joined["groups"].get(label, []))
        by_stage = {}
        for key in groups[0]["stage_times_ms"]:
            by_stage[key] = {statistic: central(groups, "stage_times_ms", key, statistic)
                             for statistic in ("mean", "p50", "p95")}
        pooled[load]["stage_times_ms"] = by_stage
        failure = {k: sum(g["failure_counts"][k] for g in groups) for k in groups[0]["failure_counts"]}
        diagnosis[load] = {"model_gauge_peak": {key: global_max(groups, "model_load", key) for key in
                                               ("running", "waiting", "kv_used_fraction")},
                           "model_gauge_samples": sum(g["model_load"]["running"]["n"] for g in groups),
                           "failure_counts": failure}

    before = read(RAW / "evidence/services-before.json")
    after = read(RAW / "evidence/services-after.json")
    app = read(RAW / "evidence/workflow.json")
    probe = read(RAW / "evidence/probe.json")
    task_changes = delta(probe)
    exact_worker_tasks = sum(n for name, n in (task_changes or {}).items()
                             if "workflow_based_app_execution" in name)
    worker_confirmed = exact_worker_tasks == len(probe["requests"]) and len(probe["requests"]) > 0
    probe_differences = {}
    for row in probe["requests"]:
        probe_differences.setdefault(row["question_id"], {})[row["diagnostics"]] = row["complete_ms"]
    probe_changes = [d[True] - d[False] for d in probe_differences.values()]
    service_stability = {
        name: {"container_changed": old["container_id"] != after[name]["container_id"],
               "restart_delta": after[name]["restart_count"] - old["restart_count"],
               "oom_killed": after[name]["oom_killed"]} for name, old in before.items()}
    variable = [q for q, values in contexts.items() if len(values) > 1]
    metrics = {"baseline": plan["config"], "formal_requests": 600, "successful": len(ids),
               "paired_by_load": pooled, "diagnosis_by_load": diagnosis, "rounds": details,
               "context_variations": variable, "observability": {
                   "server_workflow_records_matched": correlated, "server_timing_outliers": invalid,
                   "server_clock_check_passed": joined["clock_check_passed"],
                   "negative_engine_telemetry": invalid_engine,
                   "api_ingress_server_ms": None, "celery_enqueue_to_execute_ms": None,
                   "per_request_engine_prefill_and_ttft_ms": None},
               "deployment": {"workflow": app, "services": before, "stability": service_stability},
               "probe": {"requests": len(probe["requests"]), "workflow_celery_task_delta": exact_worker_tasks,
                         "worker_confirmed_by_counts": worker_confirmed, "all_task_deltas": task_changes,
                         "db_matched": len(probe["matching_workflow_runs"] or []),
                         "diagnostic_minus_plain_latency_ms": probe_changes}}
    dump = lambda path, data: path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dump(REPORTS / "S0-服务层基线统计.json", metrics)
    api = before["dify-api-1"]["effective_environment_allowlist"]
    worker = before["dify-worker-1"]["effective_environment_allowlist"]
    api_procs = next((p for p in before["dify-api-1"]["processes"] if " --workers " in p), "")
    api_count = re.search(r"--workers\s+(\d+)", api_procs)
    api_connections = re.search(r"--worker-connections\s+(\d+)", api_procs)
    api_count = api_count.group(1) if api_count else api.get("SERVER_WORKER_AMOUNT", "无")
    api_connections = api_connections.group(1) if api_connections else api.get("SERVER_WORKER_CONNECTIONS", "无")
    worker_proc = " ".join(before["dify-worker-1"]["processes"])
    prefetch = re.search(r"--prefetch-multiplier[= ](\d+)", worker_proc)
    prefetch = prefetch.group(1) if prefetch else worker.get("CELERY_PREFETCH_MULTIPLIER", "无")
    status = "已交叉印证该路径" if worker_confirmed else "与部署源码一致，任务计数未完整印证"
    gpu_model = pooled["20"]
    out = [
        "# S0 服务层基线与性能剖析", "",
        f"SB0 在 10、20 并发各跑三轮完整 100 题，共 {len(ids)}/600 个成功请求。",
        "配置沿用 Qwen3-1.7B FP16 CUDA Graph、8 序列和 2048 批 Token，Dify Celery gevent 执行槽为 6。"
        "模型上下文 4096，显存目标 0.65，Prefix Cache 关闭，Chunked Prefill 开启。原提示词，Temperature 0，输出上限 256。"
        "检索固定 320/32、单次语义查询、关闭改写和重排、最终 K=8。",
        "", "## 本机路径与生效参数", "",
        "- 压测客户端先向外部语义检索网关获取并拼装上下文，再经 nginx 调用 Dify API 的 /v1/chat-messages。",
        f"- 发布应用实际模式为 {app['app_mode']}。部署源码的高级聊天流式分支在 SSE 首次订阅时调用 "
        "workflow_based_app_execution_task.delay，由 Celery 消费任务并执行工作流，API 侧向客户端转发 SSE。",
        f"- 运行探针{status}。6 次配对请求窗口内，Celery 对应工作流任务增量为 "
        f"{exact_worker_tasks if task_changes is not None else '无'}；增强探针的工作流 ID 在数据库匹配 "
        f"{len(probe['matching_workflow_runs'] or [])} 条。",
        f"- API 侧 Gunicorn 配置为 {api_count} 个进程，每进程连接上限 {api_connections}。"
        f"Celery 实测为单个 worker 服务、6 个 gevent 执行槽，预取倍数 {prefetch}。",
        "- 可观测到客户端发送、外部检索、工作流 SSE、首段文本、流结束及 vLLM 测量窗口统计。"
        "API 接收的逐请求时点、Celery 从实际入队到开始执行的耗时均为无。"
        "从发送到收到 workflow_started 的区间包含 API 处理、入队、工作流初始化和 SSE 传输。",
        "",
        "## 端到端基线", "",
        "答对数与成功数为三轮合计，其余延迟和吞吐按轮取中位数。显存峰值和最低剩余取全部采样中的极值。",
        "",
        "| 并发 | 成功 | 精确答对 | 模糊答对 | 相似答对 | 精确 P95（s） | 全部 P95 / P99（s） | RPS | 输出 tok/s | QAT | 峰值 / 最低余量（MiB） | SLO |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for load in LOADS:
        g = pooled[load]
        q = " | ".join(ratio(g["quality_by_type"][key]) for key in ("precise", "fuzzy", "similar"))
        out.append(f"| {load} | {g['success']}/{g['requests']} | {q} | {display(g['precise_p95_s'])} "
                   f"| {display(g['overall_p95_s'])} / {display(g['overall_p99_s'])} | {display(g['rps'])} "
                   f"| {display(g['output_tps'], 1)} | {display(g['qat_rps'])} | "
                   f"{display(g['gpu_peak_mib'], 0)} / {display(g['min_device_free_mib'], 0)} "
                   f"| {g['slo_passes']}/{g['runs']} |")
    out += ["", "## 分段与模型压力", "",
            "耗时单位为 ms。每轮先计算均值，再取三轮中位数。vLLM 值使用同一测量窗口的计数器与直方图差，"
            "不同测量边界的数值不作逐请求相加。",
            "", "| 指标 | 10 并发 | 20 并发 |", "|---|---:|---:|"]
    for key, label in (("external_retrieval_and_request_setup", "外部检索及发送前准备"),
                       ("vector_gateway", "语义网关报告的检索"),
                       ("send_to_workflow_event", "Dify 发送至工作流开始事件"),
                       ("dify_send_to_persisted_workflow_start_ms", "Dify 发送至服务端记录工作流创建"),
                       ("persisted_workflow_start_to_client_event_ms", "服务端记录工作流创建至收到 SSE"),
                       ("workflow_event_to_first_text", "工作流开始事件至首段文本"),
                       ("client_ttft", "客户端 TTFT"),
                       ("dify_llm_node_server", "Dify LLM 节点执行"),
                       ("last_text_to_complete", "末段文本至完整响应结束")):
        values = " | ".join(display(pooled[load]["stage_times_ms"].get(key, {}).get("mean")) for load in LOADS)
        out.append(f"| {label} | {values} |")
    for key, label in (("engine_ttft_ms", "vLLM TTFT"), ("engine_queue_ms", "vLLM 请求排队"),
                       ("engine_prefill_ms", "vLLM Prefill"), ("engine_decode_ms", "vLLM Decode")):
        values = " | ".join(display(pooled[load][key]) for load in LOADS)
        out.append(f"| {label} | {values} |")
    for key, label, unit in (("running", "vLLM 在跑请求采样峰值", 1),
                             ("waiting", "vLLM 等待请求采样峰值", 1),
                             ("kv_used_fraction", "vLLM KV Cache 采样峰值（%）", 100)):
        readings = [diagnosis[load]["model_gauge_peak"][key] for load in LOADS]
        values = " | ".join(display(value * unit if value is not None else None, 1) for value in readings)
        out.append(f"| {label} | {values} |")
    out += ["", "## 对 S1 的判断", "",
            "- 先比较 Celery 执行槽 4、6、8。确认服务健康且还有资源余量，再决定是否继续 10、12。"
            "保留同期 6 槽对照，关注精确 P95、发往 Dify 至工作流开始事件、vLLM 排队与错误数。",
            f"- Gunicorn 当前为 {api_count} 个进程、每进程连接上限 {api_connections}。Celery 对照中应固定这一设置。"
            "若升高 Celery 容量后启动等待仍高，再单独提高 API 连接容量验证它对 20 并发 SSE 的影响。",
            f"- 20 并发下设备显存最低剩余 {display(gpu_model['min_device_free_mib'], 0)} MiB，"
            f"长期部署验收线暂定为 512 MiB。正式组的模型压力来自 "
            f"{diagnosis['10']['model_gauge_samples']}／{diagnosis['20']['model_gauge_samples']} 个一秒采样点。",
            f"- 核验 {len(ids)} 个独立新会话，同题上下文指纹变化 {len(variable)} 道。"
            "自动评分沿用 M6 冻结规则，Q047 的已知误判仍按相同口径记录。",
            "- 探针中的额外采样只用于检查可观测性，三组探针对时延开销仅提供粗略观察，均排除在正式基线之外。",
            "- 逐轮及可观测性详情在 S0-服务层基线统计.json。逐请求、服务配置、探针和原始指标在 raw/S0。",
            ""]
    if correlated:
        pos = out.index("## 分段与模型压力") + 2
        out[pos:pos] = [
            f"以会话 ID 匹配 {correlated} 条工作流。{invalid} 条请求的墙钟和单调时钟耗时相差超过 50 ms，"
            "或跨组件时序不合理，剔除出服务器与客户端的跨时钟分段。",
            f"10／20 并发的跨时钟分段分别保留 {pooled['10']['cross_clock_valid_count']}／"
            f"{pooled['20']['cross_clock_valid_count']} 条。端到端耗时基于客户端单调时钟，覆盖全部正式请求。",
            "",
        ]
    if invalid_engine:
        examples = "，".join(f"{name} {metric}={val:.2f} ms"
                            for name, readings in invalid_engine.items() for metric, val in readings.items())
        out.insert(-1, f"- 引擎遥测出现异常负值（{examples}）。对应轮的该指标保留原始记录并剔除汇总，"
                       "该轮的端到端延迟、答对数和成功率照常统计。")
    (REPORTS / "S0-服务层基线与性能剖析.md").write_text("\n".join(out), encoding="utf-8")
    print(json.dumps({"completed": len(details), "successful": len(ids), "probe_task_delta": task_changes,
                      "context_variations": variable}, ensure_ascii=False))


if __name__ == "__main__":
    main()
