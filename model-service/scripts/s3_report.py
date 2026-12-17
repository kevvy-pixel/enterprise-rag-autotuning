import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

from m6_report import audit_group, ratio, summary
from s0_report import display, stage_times
from stage3_run import DEV, app_python, dump, utc_now, worker_concurrency
from stage3_summarize import rows

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/S3"
REPORTS = ROOT / "reports"
LOADS = ("10", "20")
KINDS = ("precise", "fuzzy", "similar")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restore_check():
    original = read(RAW / "evidence/app-limit-before.json")
    restored = read(RAW / "evidence/app-limit-restored.json")
    assert original == restored
    for _ in range(50):
        api = subprocess.check_output(["docker", "top", "dify-api-1", "-eo", "pid,args"], text=True, timeout=15)
        if "--worker-connections 10 " in api and "--workers 1 " in api and worker_concurrency() == [6]:
            result = {"worker": 6, "api_workers": 1, "api_connections": 10, "app_admission": restored,
                      "checked_at": utc_now()}
            dump(RAW / "evidence/restored-settings.json", result)
            return result
        time.sleep(2)
    raise RuntimeError("S3 cleanup has not restored service settings")


def report():
    complete = read(RAW / "complete.json")
    plan = read(RAW / "schedule.json")
    restored = restore_check()
    type_info = app_python("""
import json
from core.app.features.rate_limiting import RateLimit
cls = RateLimit.enter.__globals__["AppInvokeQuotaExceededError"]
print(json.dumps(dict(name=cls.__name__, http_code=getattr(cls, "code", None), status_code=getattr(cls, "status_code", None))))
""")
    deployed_error = json.loads(type_info.splitlines()[-1])
    dump(RAW / "evidence/admission-error-mapping.json", deployed_error)
    assert complete["temporary_keys_removed"]
    cleanup = (ROOT / "raw/s3-cleanup-status.log").read_text()
    assert "enterprise-rag-s3-temp" not in cleanup and "enterprise-semantic-gateway" not in cleanup
    expected = {q["question_id"]: q["question_type"] for q in rows(DEV)}
    ids, contexts, orders = set(), defaultdict(set), {}
    details = {}
    groups = defaultdict(lambda: defaultdict(list))
    for label, stats in complete["groups"].items():
        cap, seed, load = label.split("-")
        cap, load = cap[3:], load[1:]
        folder = RAW / "formal" / label
        order = orders.setdefault(seed, stats["order"])
        records = audit_group(folder, expected, order, load, stats, ids, contexts, expected_worker=plan["worker"])
        invalid = {key: q["mean_ms"] for key, q in stats["engine"].items()
                   if isinstance(q, dict) and q["mean_ms"] is not None and q["mean_ms"] < 0}
        clean = stats | {"engine": {key: (q | {"mean_ms": None} if key in invalid else q)
                                    for key, q in stats["engine"].items()}}
        details[label] = stats | {"invalid_engine_telemetry": invalid,
                                  "times_success_ms": stage_times(list(records.values()))}
        groups[cap][load].append((label, records, clean, folder))
    assert len(details) in (4, 8)
    pooled = {}
    for cap, arms in groups.items():
        pooled[cap] = {}
        for load, block in arms.items():
            labels, data, stats, folders = zip(*block, strict=True)
            assert len(labels) == 2
            g = summary(data, stats, folders)
            for k in ("http_429", "timeouts", "before_dify", "broker_samples", "broker_positive_samples",
                      "model_waiting_samples"):
                g[k] = sum(m[k] for m in stats)
            for k in ("broker_pending_peak", "model_waiting_peak"):
                g[k] = max((m[k] for m in stats if m[k] is not None), default=None)
            g["attempt_rps"] = median(m["requests"] / m["time_s"] for m in stats)
            g["failure_rate_pct"] = 100 * (1 - g["success"] / g["requests"])
            g["request_failures_by_http_code"] = {status: sum(m["failure_status"].get(status, 0) for m in stats)
                                                 for status in {s for m in stats for s in m["failure_status"]}}
            pooled[cap][load] = g
    retained = "0"
    if "8" in pooled:
        candidate = pooled["8"]
        if all(candidate[l]["slo_passes"] == candidate[l]["runs"]
               and all(candidate[l]["quality_by_type"][k][0] >= pooled["0"][l]["quality_by_type"][k][0] for k in KINDS)
               and candidate[l]["precise_p95_s"] < pooled["0"][l]["precise_p95_s"] for l in LOADS):
            retained = "8"
    formal = 80 * len(details)
    changed = [q for q, values in contexts.items() if len(values) > 1]
    result = {"formal": formal, "success": len(ids), "metrics": pooled, "rounds": details,
              "selected_app_active_limit": int(retained), "restored": restored, "context_variations": changed,
              "queue_evidence": complete["queue_evidence"], "deployed_admission_error_mapping": deployed_error}
    dump(REPORTS / "S3-队列与任务调度统计.json", result)

    setting = "不设额外应用层活跃请求上限" if retained == "0" else "应用层活跃请求上限 8"
    lines = [
        "# S3 队列与任务调度", "",
        f"保留 **{setting}**。完成 {formal} 条正式请求，{len(ids)} 条成功。",
        "对照现有应用设置和仅在测试应用启用的原生上限 8。候选选择与 Celery 8 槽对齐。"
        "该上限超过时直接拒绝，负载保持原 10／20 并发闭环，流式输出、无客户端显式重试，超时与其它配置固定。"
        "两档各两轮同一批 80 道开发题，每题新会话，同轮题序一致。Gunicorn 1 进程、10 连接，"
        "vLLM FP16 CUDA Graph 8/2048，Celery 预取倍数 1。",
        "",
        "| 活跃上限 | 外部并发 | 成功 | HTTP 400／429 | 超时 | 失败率 | 成功请求精确 P95（秒） | 成功 RPS | QAT | 精确／模糊／相似答对 | SLO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for load in LOADS:
        for cap, values in pooled.items():
            g = values[load]
            label = "沿用现有" if cap == "0" else "8"
            accuracy = "／".join(ratio(g["quality_by_type"][k]) for k in KINDS)
            lines.append(f"| {label} | {load} | {g['success']}/{g['requests']} | {g['request_failures_by_http_code'].get('400', 0)}／{g['http_429']} | {g['timeouts']} "
                         f"| {g['failure_rate_pct']:.1f}% | {display(g['precise_p95_s'])} | {display(g['rps'])} "
                         f"| {display(g['qat_rps'])} | {accuracy} | {g['slo_passes']}/{g['runs']} |")
    lines += ["", "## 队列证据", "",
              "| 活跃上限 | 外部并发 | Redis 工作流待处理峰值 | Redis 非空采样／采样总数 | vLLM 等待峰值 | 最低剩余显存（MiB） |",
              "|---|---:|---:|---:|---:|---:|"]
    for load in LOADS:
        for cap, values in pooled.items():
            g = values[load]
            label = "沿用现有" if cap == "0" else "8"
            broker_count = f"{g['broker_positive_samples']}/{g['broker_samples']}" if g["broker_samples"] else "无"
            lines.append(f"| {label} | {load} | {display(g['broker_pending_peak'], 0)} "
                         f"| {broker_count} | {display(g['model_waiting_peak'], 0)} "
                         f"| {display(g['min_device_free_mib'], 0)} |")
    lines += [
        "", "- Redis 仅只读采样 Celery 工作流队列中的待取消息，范围限于该队列，未包含 Worker 已取走的预取任务。"
        "采样约每秒一次，单请求真实排队时间为无。",
        "- 上限 8 的正式测量窗口内缺少有效 Redis 队列采样，候选的 Redis 队列深度为无。",
        f"- 限制器源码在超过上限时抛出 {deployed_error['name']}。表格按逐请求 HTTP 状态计数，"
        "失败响应体未采集。",
        "- 失败包含拒绝、超时、发送前失败与其他响应失败。每个计划请求均计入成功率、准确率和 SLO 分母。"
        "成功请求的 P95 需结合失败率和 QAT 解读。闭环遇到快速拒绝时会更快发出下一题。",
        f"- 上下文指纹变化 {len(changed)} 道。沿用主评分规则。本轮使用筛查数据，完整 100 题多轮验证留到 S5。",
        "- 已核验测试应用恢复原准入配置，Gunicorn 为 1 进程、10 连接，Celery 恢复 6 槽。",
        "",
    ]
    (REPORTS / "S3-队列与任务调度报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"formal": formal, "success": len(ids), "selected_app_active_limit": int(retained),
                      "context_variations": changed}, ensure_ascii=False))


if __name__ == "__main__":
    report()
