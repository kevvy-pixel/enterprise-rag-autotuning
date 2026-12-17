import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

from m0_summarize import change, samples
from m6_report import audit_group, ratio, summary
from s0_report import display, engine_load, failure_counts, stage_times
from stage3_run import DEV, dump, utc_now, worker_concurrency
from stage3_summarize import rows

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/S2"
REPORTS = ROOT / "reports"
LOADS = ("10", "20")
KINDS = ("precise", "fuzzy", "similar")


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def restore_check():
    for _ in range(50):
        api = subprocess.check_output(["docker", "top", "dify-api-1", "-eo", "pid,args"], text=True, timeout=15)
        if "--worker-connections 10 " in api and "--workers 1 " in api and worker_concurrency() == [6]:
            result = {"worker": 6, "api_workers": 1, "api_connections": 10, "checked_at": utc_now()}
            dump(RAW / "evidence/restored-settings.json", result)
            return result
        time.sleep(2)
    raise RuntimeError("S2 cleanup has not restored both API and Worker settings")


def report():
    complete = read(RAW / "complete.json")
    plan = read(RAW / "schedule.json")
    restored = restore_check()
    assert complete["temporary_keys_removed"]
    cleanup = (ROOT / "raw/s2-cleanup-status.log").read_text()
    assert "enterprise-rag-s2-temp" not in cleanup and "enterprise-semantic-gateway" not in cleanup
    expected = {q["question_id"]: q["question_type"] for q in rows(DEV)}
    reference = read(RAW / "evidence/services-before.json")
    ids, contexts, orders = set(), defaultdict(set), {}
    groups = {arm: {load: [] for load in LOADS} for arm in LOADS}
    details = {}
    for label, stats in complete["groups"].items():
        api, seed, load = label.split("-")
        arm, load = api[1:], load[1:]
        snapshot = read(RAW / "evidence" / f"{api}-{seed}-services.json")
        assert all(snapshot[name]["container_id"] == reference[name]["container_id"]
                   for name in ("dify-worker-1", "dify-nginx-1", "enterprise-rag-s2-temp"))
        assert "--worker-connections " + arm + " " in " ".join(snapshot["dify-api-1"]["processes"])
        assert "--workers 1 " in " ".join(snapshot["dify-api-1"]["processes"])
        path = RAW / "formal" / label
        order = orders.setdefault(seed, stats["order"])
        records = audit_group(path, expected, order, load, stats, ids, contexts, expected_worker=plan["worker"])
        raw = list(records.values())
        gauge = engine_load(raw, RAW / "engine-live" / f"{label}.jsonl")
        spans = stage_times(raw)
        preempt = change(samples((path / "engine-before.prom").read_text(encoding="utf-8")),
                         samples((path / "engine-after.prom").read_text(encoding="utf-8")),
                         "vllm:num_preemptions_total")
        invalid = {key: val["mean_ms"] for key, val in stats["engine"].items()
                   if isinstance(val, dict) and val["mean_ms"] is not None and val["mean_ms"] < 0}
        engine = {key: (val | {"mean_ms": None} if key in invalid else val) for key, val in stats["engine"].items()}
        clean = stats | {"engine": engine}
        details[label] = {"engine_load": gauge, "spans_ms": spans, "failures": failure_counts(raw),
                          "preemptions": preempt, "engine_stat_anomalies": invalid, "summary": stats}
        groups[arm][load].append((seed, records, clean, path))
    assert len(details) == 8 and sum(v["summary"]["requests"] for v in details.values()) == 640

    pooled = {}
    for arm, by_load in groups.items():
        pooled[arm] = {}
        for load, runs in by_load.items():
            runs.sort(key=lambda r: r[0])
            seeds, records, measurements, paths = zip(*runs, strict=True)
            assert len(seeds) == 2
            g = summary(records, measurements, paths)
            ds = [details[f"a{arm}-{seed}-c{load}"] for seed in seeds]
            for key in ("send_to_workflow_event", "client_ttft"):
                values = [d["spans_ms"][key]["mean"] for d in ds if key in d["spans_ms"]]
                g[key + "_ms"] = median(values) if values else None
            g["waiting_requests_peak"] = max((p["engine_load"]["waiting"]["max"] for p in ds
                                               if p["engine_load"]["waiting"]["max"] is not None), default=None)
            g["preemptions"] = sum(d["preemptions"] for d in ds) if all(d["preemptions"] is not None for d in ds) else None
            pooled[arm][load] = g

    compared = {}
    scored = True
    for load in LOADS:
        a, b = pooled["10"][load], pooled["20"][load]
        rounds = []
        for base, candidate in zip(groups["10"][load], groups["20"][load], strict=True):
            assert base[0] == candidate[0]
            x, y = base[2], candidate[2]
            rounds.append({"seed": base[0], "p95_gain_pct": 100 * (1 - y["precision_p95"] / x["precision_p95"]),
                           "qat_gain_pct": 100 * (y["qats"] / x["qats"] - 1),
                           "rps_gain_pct": 100 * (y["rps"] / x["rps"] - 1)})
        quality = {kind: b["quality_by_type"][kind][0] - a["quality_by_type"][kind][0] for kind in KINDS}
        med = {k: median(r[k] for r in rounds) for k in ("p95_gain_pct", "qat_gain_pct", "rps_gain_pct")}
        scored &= b["slo_passes"] == b["runs"] and not any(n < 0 for n in quality.values())
        scored &= min(med["p95_gain_pct"], med["qat_gain_pct"]) >= -plan["screening_loss_limit_pct"]
        compared[load] = {"paired_pct": rounds, "median_gain_pct": med, "quality_delta": quality}
    target = compared["20"]["median_gain_pct"]
    promote = scored and max(target["p95_gain_pct"], target["qat_gain_pct"]) >= plan["screening_gain_pct"]
    changed = [k for k, values in contexts.items() if len(values) > 1]
    result = {"selected_api_connection_limit": 20 if promote else 10, "promotion_rule_passed": promote,
              "formal": 640, "successful": len(ids), "metrics": pooled, "pairwise_comparison": compared,
              "rounds": details, "context_variations": changed, "restored": restored}
    dump(REPORTS / "S2-API与通信参数优化统计.json", result)

    lines = [
        "# S2 API 与通信参数优化", "",
        f"每进程连接上限 {result['selected_api_connection_limit']} 进入下一阶段。"
        f"两档连接上限、两档外部并发各测两轮，每轮完整回放同一批 80 道开发题。{len(ids)}/640 个请求成功。",
        "Gunicorn 固定 1 个 gevent 进程，比较每进程上限 10 和 20。Celery 固定 8 槽，"
        "Qwen3-1.7B FP16 CUDA Graph 固定 8/2048。检索、生成、超时和重试固定。"
        "同一种子下两配置题序一致，连接上限执行顺序按轮轮换，每组预热三题。", "",
        "S1 把 Celery 从 8 增至 10 槽时，Dify 至工作流开始的区间下降，vLLM 排队增加。本轮单独提高 API 连接容量，"
        "检验入口容量是否还能改善端到端结果。", "",
        "| API 连接上限 | 外部并发 | 成功 | 精确／模糊／相似答对 | 精确 P95（秒） | 全部 P95（秒） | RPS | QAT | 最低剩余显存（MiB） | SLO |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for load in LOADS:
        for arm in LOADS:
            g = pooled[arm][load]
            scores = "／".join(ratio(g["quality_by_type"][k]) for k in KINDS)
            lines.append(f"| {arm} | {load} | {g['success']}/{g['requests']} | {scores} | {display(g['precise_p95_s'])} "
                         f"| {display(g['overall_p95_s'])} | {display(g['rps'])} | {display(g['qat_rps'])} "
                         f"| {display(g['min_device_free_mib'], 0)} | {g['slo_passes']}/{g['runs']} |")
    lines += [
        "", "## 分段与配对收益", "",
        "| 外部并发 | 发往 Dify 至工作流开始事件（秒） | vLLM 排队均值（ms） | vLLM 等待峰值 | vLLM 抢占总数 | 精确 P95 降幅 | QAT 变化 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for load in LOADS:
        a, b = pooled["10"][load], pooled["20"][load]
        span = " → ".join(display(g["send_to_workflow_event_ms"] / 1000) for g in (a, b))
        queue = " → ".join(display(g["engine_queue_ms"]) for g in (a, b))
        wait = " → ".join(display(g["waiting_requests_peak"], 0) for g in (a, b))
        preempt = " → ".join(display(g["preemptions"], 0) for g in (a, b))
        gains = compared[load]["median_gain_pct"]
        lines.append(f"| {load} | {span} | {queue} | {wait} | {preempt} "
                     f"| {gains['p95_gain_pct']:+.1f}% | {gains['qat_gain_pct']:+.1f}% |")
    lines += [
        "", "表中绝对延迟和吞吐为两轮中位数，百分比为同轮配对后取中位数。"
        "发往 Dify 至收到工作流开始事件覆盖 API、队列、初始化和 SSE 传输。纯 API 接入等待和 Celery 排队时间均为无。",
        "", "## 晋级与运行边界", "",
        "- 筛查条件为各档三类答对数达到同期基线、两档四组通过 SLO、两项配对性能指标每档回退不超过 5%，"
        "并要求 20 并发精确题 P95 或 QAT 至少改善 5%。",
        f"- 核验 {len(ids)} 个新会话。同题的上下文指纹变化 {len(changed)} 道。"
        "冻结评分规则在两组一致，已知 Q047 的评分边界沿用既有记录。",
        "- 本轮用开发集双轮筛查。连接池、Keep-Alive 及其他网关参数沿用基线；API 连接上限的收益按当前 Celery 和模型容量解释。",
        "- 实验后已核验 API 为 1 进程、每进程 10 连接，Celery 为 6 槽。原始记录在 raw/S2。",
        "",
    ]
    (REPORTS / "S2-API与通信参数优化报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"formal": 640, "success": len(ids), "selected_api_connection_limit": result["selected_api_connection_limit"],
                      "context_variations": changed}, ensure_ascii=False))


if __name__ == "__main__":
    report()
