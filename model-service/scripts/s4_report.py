import json
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from m0_summarize import change, samples
from m6_report import audit_group, ratio, summary
from s0_report import display, engine_load, failure_counts, stage_times
from s3_run import get_limit
from stage3_run import DEV, dump, utc_now, worker_concurrency
from stage3_summarize import rows

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/S4"
REPORT = ROOT / "reports"
LOADS = ("10", "20")
KINDS = ("precise", "fuzzy", "similar")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restore_check():
    for _ in range(50):
        api = subprocess.check_output(["docker", "top", "dify-api-1", "-eo", "pid,args"], text=True, timeout=15)
        if "--worker-connections 10 " in api and "--workers 1 " in api and worker_concurrency() == [6]:
            admission = get_limit()
            assert admission == read(RAW / "evidence/admission.json")
            result = {"worker": 6, "api_workers": 1, "api_connections": 10, "app_admission": admission,
                      "checked_at": utc_now()}
            dump(RAW / "evidence/restored-settings.json", result)
            return result
        time.sleep(2)
    raise RuntimeError("S4 cleanup has not restored service settings")


def count_changes(base, candidate):
    return {k: candidate["quality_by_type"][k][0] - base["quality_by_type"][k][0] for k in KINDS}


def measurements(complete):
    expected = {r["question_id"]: r["question_type"] for r in rows(DEV)}
    before = read(RAW / "evidence/services-before.json")
    contexts, ids, order = defaultdict(set), set(), None
    metrics, details = defaultdict(dict), {}
    for label, stats in complete["groups"].items():
        arm, load = label.rsplit("-c", 1)
        slots = int(arm.split("-")[0][1:])
        service = read(RAW / "evidence" / f"{arm}-services.json")
        assert all(service[n]["container_id"] == before[n]["container_id"]
                   for n in ("dify-api-1", "dify-nginx-1", "enterprise-rag-s4-temp"))
        assert f"-P gevent -c {slots} " in " ".join(service["dify-worker-1"]["processes"])
        path = RAW / "formal" / label
        if order is None:
            order = stats["order"]
        data = audit_group(path, expected, order, load, stats, ids, contexts, expected_worker=slots)
        invalid = {key: v["mean_ms"] for key, v in stats["engine"].items()
                   if isinstance(v, dict) and v["mean_ms"] is not None and v["mean_ms"] < 0}
        clean = stats | {"engine": {key: (v | {"mean_ms": None} if key in invalid else v)
                                    for key, v in stats["engine"].items()}}
        g = summary([data], [clean], [path])
        traces = list(data.values())
        pressure = engine_load(traces, RAW / "engine-live" / f"{label}.jsonl")
        stages = stage_times(traces)
        g.update(waiting_peak=pressure["waiting"]["max"], running_peak=pressure["running"]["max"],
                 kv_used_peak=pressure["kv_used_fraction"]["max"],
                 preemptions=change(samples((path / "engine-before.prom").read_text(encoding="utf-8")),
                                    samples((path / "engine-after.prom").read_text(encoding="utf-8")),
                                    "vllm:num_preemptions_total"),
                 workflow_event_mean_ms=stages.get("send_to_workflow_event", {}).get("mean"))
        metrics[arm][load] = g
        details[label] = {"group": stats, "stages_ms": stages, "model_pressure": pressure,
                          "failures": failure_counts(traces), "negative_engine_telemetry": invalid}
    changed = [qid for qid, digests in contexts.items() if len(digests) > 1]
    return metrics, details, len(ids), changed


def select(metrics, complete, plan):
    base = plan["baseline"]
    comparisons, eligible, alternate = {}, [], []
    if set(metrics[base]) != set(LOADS):
        return comparisons, [], []
    for arm, loads in metrics.items():
        if arm == base or set(loads) != set(LOADS):
            continue
        checks = {}
        for load in LOADS:
            a, b = metrics[base][load], loads[load]
            checks[load] = {"precision_p95_gain_pct": 100 * (1 - b["precise_p95_s"] / a["precise_p95_s"]),
                            "rps_gain_pct": 100 * (b["rps"] / a["rps"] - 1),
                            "qat_gain_pct": 100 * (b["qat_rps"] / a["qat_rps"] - 1),
                            "quality_delta": count_changes(a, b)}
        engine = arm.split("-", 1)[1]
        free_start = complete["startup"][engine].get("startup_free_mib")
        memory = min(x["min_device_free_mib"] for x in loads.values())
        slo_quality = all(
            loads[load]["slo_passes"] == 1
            and min(item["quality_delta"].values()) >= 0
            and not complete["groups"][arm + "-c" + load]["oom_observed"]
            for load, item in checks.items()
        )
        target = plan["target_free_mib"]
        resource = memory >= target and free_start is not None and free_start >= target
        loss = all(g["precision_p95_gain_pct"] >= -5 and g["qat_gain_pct"] >= -5 for g in checks.values())
        gain = any(g["precision_p95_gain_pct"] >= 5 or g["qat_gain_pct"] >= 5 for g in checks.values())
        comparisons[arm] = {"by_load": checks, "quality_and_slo": slo_quality, "headroom_pass": resource,
                            "screening_gain_pass": loss and gain, "min_free_mib": memory,
                            "startup_free_mib": free_start}
        if slo_quality and loss and gain:
            (eligible if resource else alternate).append(arm)
    def rank(arm):
        m = metrics[arm]
        return (max(g["precise_p95_s"] for g in m.values()), -min(g["qat_rps"] for g in m.values()),
                -comparisons[arm]["min_free_mib"])
    return comparisons, sorted(eligible, key=rank)[:2], sorted(alternate, key=rank)


def contrasts(metrics):
    base = "s8-b2048"
    effects = {load: {} for load in LOADS}
    items = ["s8-b2048", "s8-b1024", "s4-b2048", "s12-b2048"]
    for load in LOADS:
        for engine in items:
            p = metrics.get(f"w6-{engine}", {}).get(load)
            q = metrics.get(f"w8-{engine}", {}).get(load)
            if p and q:
                effects[load][engine] = p["precise_p95_s"] - q["precise_p95_s"]
    return {load: {engine: {"worker_gain_s": gain,
                            "interaction_vs_s8_b2048_s": gain - values[base] if base in values else None}
                   for engine, gain in values.items()} for load, values in effects.items()}


def main():
    complete = read(RAW / "complete.json")
    plan = read(RAW / "schedule.json")
    restored = restore_check()
    assert complete["temporary_keys_removed"]
    cleanup = (ROOT / "raw/s4-cleanup-status.log").read_text()
    assert "enterprise-rag-s4-temp" not in cleanup and "enterprise-semantic-gateway" not in cleanup
    metrics, details, success, changes = measurements(complete)
    comparisons, finalists, conditional = select(metrics, complete, plan)
    effects = contrasts(metrics)
    formal = sum(g["group"]["requests"] for g in details.values())
    data = {"formal": formal, "success": success, "metrics": metrics, "rounds": details,
            "comparisons_vs_reference": comparisons, "interaction": effects, "s5_finalists": finalists,
            "conditional_memory_candidates": conditional, "startup": complete["startup"],
            "unavailable": complete["unavailable"], "restored": restored, "context_variations": changes}
    dump(REPORT / "S4-服务与推理联合搜索统计.json", data)
    doc = [
        "# S4 服务与推理联合搜索", "",
        f"完成 {formal} 次正式请求，{success} 次成功。同期基线为 6 槽、vLLM 8 序列和 2048 批 Token。",
        "每个配置两档并发各一轮，每轮同一批 80 道开发题。固定 Qwen3-1.7B FP16 CUDA Graph、"
        "GPU 显存目标 0.65、RAG 320/32 单查询无改写和重排且 K=8。Gunicorn 1 进程、10 连接，"
        "Celery 预取 1，应用沿用不增加活跃请求上限。四个推理块依次运行，块内轮换 Worker 和并发顺序。",
        "", "## CUDA Graph 启动检查", "",
        "| vLLM 序列数／批 Token | 启动成功 | 图捕获 | 启动后剩余显存（MiB） | 引擎 KV Cache 容量（Token） |",
        "|---|---|---|---:|---:|",
    ]
    for name, state in complete["startup"].items():
        capacity = re.search(r"GPU KV cache size:\s+([\d,]+)", " ".join(state.get("resource_lines", ())))
        tokens = capacity.group(1) if capacity else "无"
        doc.append(f"| {name} | {'是' if state['available'] else '否'} | {'是' if state.get('graph_captured') else '无'} "
                   f"| {display(state.get('startup_free_mib'), 0)} | {tokens} |")
    doc += ["", "## 全链路结果", "",
            "| Celery／vLLM 配置 | 并发 | 成功 | 精确／模糊／相似答对 | 精确 P95（秒） | 全部 P95（秒） | RPS | QAT |"
            " vLLM 等待峰值／抢占 | 最低剩余显存（MiB） | SLO |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm, by_load in metrics.items():
        for load in LOADS:
            if load not in by_load:
                continue
            g = by_load[load]
            q = "／".join(ratio(g["quality_by_type"][k]) for k in KINDS)
            doc.append(f"| {arm} | {load} | {g['success']}/{g['requests']} | {q} | {display(g['precise_p95_s'])} "
                       f"| {display(g['overall_p95_s'])} | {display(g['rps'])} | {display(g['qat_rps'])} "
                       f"| {display(g['waiting_peak'], 0)}／{display(g['preemptions'], 0)} "
                       f"| {display(g['min_device_free_mib'], 0)} | {'通过' if g['slo_passes'] else '未通过'} |")
    doc += ["", "## 服务与推理调度的交互", "",
            "固定推理配置，计算 Celery 从 6 槽加到 8 槽带来的精确题 P95 降幅（秒），再减去 8/2048 的同一降幅。"
            "正值代表加槽在该推理配置下获得更大的延迟收益。单轮结果用于观察交互方向。",
            "", "| 并发 | vLLM 配置 | 加槽 P95 降幅（秒） | 相对 8/2048 的收益差（秒） |",
            "|---:|---|---:|---:|"]
    for load, values in effects.items():
        for engine, g in values.items():
            doc.append(f"| {load} | {engine} | {display(g['worker_gain_s'])} "
                       f"| {display(g['interaction_vs_s8_b2048_s'])} |")
    doc += ["", "## S5 候选", ""]
    if finalists:
        doc.append("建议入围 **" + "、".join(finalists) + "**，同期基线保留用于完整题集多轮验证。")
    else:
        doc.append("本轮充分满足质量、SLO、性能和显存余量的候选为无。")
    if conditional:
        doc.append("性能方向值得复核、当前显存余量未达线的配置为 " + "、".join(conditional) + "。")
    doc += [
        "- 筛查要求两档三类答对数达到同期基线，整组 SLO 达标，且无 OOM。两档精确 P95 与 QAT 每项回退至多 5%，"
        "至少一项改善 5%。两档稳态和启动后的显存余量均达到 512 MiB 才入围。先按较差档精确 P95 排序，"
        "再参考较低档 QAT 和显存余量。",
        f"- 同题上下文指纹变化 {len(changes)} 道。已知 Q047 的评分边界沿用统一冻结规则。",
        "- 队列峰值来自约一秒采样。当引擎计时出现负值时，统计保留原值并排除该指标的汇总。"
        "实际服务重启与 OOM 检查、未完成组合和逐请求记录保留在 raw/S4。",
        "- 实验后已核验 Celery 恢复 6 槽，Gunicorn 保持 1 进程、每进程 10 连接，应用沿用原准入设置。",
        "",
    ]
    (REPORT / "S4-服务与推理联合搜索报告.md").write_text("\n".join(doc), encoding="utf-8")
    print(json.dumps({"formal": formal, "success": success, "s5_finalists": finalists,
                      "conditional": conditional, "unavailable": complete["unavailable"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
