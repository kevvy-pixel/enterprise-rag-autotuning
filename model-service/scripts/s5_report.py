import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

from m6_report import audit_group, ratio, summary
from s0_report import display
from s3_run import get_limit
from stage3_run import dump, utc_now, worker_concurrency
from stage3_summarize import correct, covered, quantile, rows

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/S5"
REPORT = ROOT / "reports"
LOADS = ("10", "20")
KINDS = ("precise", "fuzzy", "similar")
ARMS = {"sb0": "SB0 · 6 槽、8/2048", "candidate": "候选 · 8 槽、8/1024"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_restored():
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
    raise RuntimeError("S5 cleanup has not restored service settings")


def quality_and_timings(records, duration):
    good = [r for r in records if r["success"]]
    p95 = quantile([r["complete_ms"] for r in good], .95)
    e95 = quantile([r["complete_ms"] for r in good if r["question_type"] == "precise"], .95)
    result = {"requests": len(records), "success": len(good), "failed": len(records) - len(good),
              "overall_p95_s": p95, "precise_p95_s": e95, "success_rps": len(good) / duration,
              "qat": sum(correct(r) and covered(r) and r["complete_ms"] <= 20_000 for r in records) / duration,
              "slo": bool(records) and len(good) >= .95 * len(records) and p95 is not None and p95 <= 20}
    return result


def sustained(path, arm, plan, official, expected, seen, contexts):
    raw = rows(path / "full/requests.jsonl")
    manifest = read(path / "full/manifest.json")
    required = plan["arms"][arm]["worker"]
    duration = plan["stability_seconds_each"]
    start = manifest["load_started_monotonic"]
    deadline = manifest["submission_deadline_monotonic"]
    assert abs(deadline - start - duration) < 1e-6 and duration == manifest["nominal_duration_s"] == 900
    assert len(raw) == manifest["planned"] == official["requests"]
    assert manifest["worker_concurrency"] == [required]
    assert manifest["actual_peak"] == manifest["requested_concurrency"] == plan["stability_load"] == 20
    assert set(manifest["question_order"]) == set(expected)
    assert not manifest["scheduler_cancelled"]
    assert {r["question_id"] for r in raw} == set(expected)
    for r in raw:
        assert r["question_type"] == expected[r["question_id"]]
        if not r["success"]:
            continue
        assert r["request_did_not_include_conversation_id"] and r.get("eof_ms") is not None
        cid = r["conversation_id"]
        assert cid and cid not in seen
        seen.add(cid)
        trace = r["trace"]
        assert trace["rewrite_calls"] == trace["rerank_calls"] == 0 and trace["vector_calls"] == 1
        assert len(r["ordered_segments"]) <= 8
        contexts[r["question_id"]].add(trace["context_sha256"])
    resource = rows(path / "resources.jsonl")
    engine = rows(RAW / "engine-live" / f"{path.name}.jsonl")
    windows = []
    for i in range(3):
        left, right = start + i * 300, start + (i + 1) * 300
        subset = [r for r in raw if left <= r["start_monotonic"] < right]
        e = [r for r in engine if left <= r["monotonic"] < right]
        g = [r for r in resource if left <= r["monotonic"] < right]
        free = [float(r["free_mib"]) for r in g if r.get("free_mib", "").isdigit()]
        waiting = [r["waiting"] for r in e if r.get("waiting") is not None]
        cache = [r["kv_used_fraction"] for r in e if r.get("kv_used_fraction") is not None]
        windows.append(quality_and_timings(subset, 300) | {
            "minute_from": i * 5, "minute_to": (i + 1) * 5,
            "free_mib_min": min(free, default=None), "waiting_peak": max(waiting, default=None),
            "kv_used_peak": max(cache, default=None), "engine_samples": len(e), "gpu_samples": len(free),
            "gpu_samples_under_floor": sum(value < plan["min_memory_free_mib"] for value in free),
        })
    ending = max(r["end_monotonic"] for r in raw)
    last_start = max(r["start_monotonic"] for r in raw)
    assert ending >= deadline and last_start >= deadline - 20
    return {"nominal_duration_s": duration, "drain_s": ending - deadline,
            "end_to_end": quality_and_timings(raw, duration), "windows": windows,
            "after_deadline_started": sum(r["start_monotonic"] >= deadline for r in raw),
            "free_mib_min_all": official["free_mib_min"],
            "peak_gpu_mib": official["gpu_peak_mib"], "oom_or_cancel": manifest["scheduler_cancelled"],
            "engine_attributable": official["engine"]["attributable"]}


def compare(pooled, paired, complete, continuous, plan):
    by_load = {}
    for load in LOADS:
        a, b = pooled["sb0"][load], pooled["candidate"][load]
        trials = []
        for seed in (4560, 4561, 4562):
            x, y = paired[f"sb0-seed{seed}-c{load}"], paired[f"candidate-seed{seed}-c{load}"]
            trials.append({"seed": seed, "p95_gain_pct": 100 * (1 - y["precision_p95"] / x["precision_p95"]),
                           "qat_gain_pct": 100 * (y["qats"] / x["qats"] - 1),
                           "rps_gain_pct": 100 * (y["rps"] / x["rps"] - 1)})
        by_load[load] = {"pairs": trials,
                         "median_gain_pct": {k: median(t[k] for t in trials) for k in (
                             "p95_gain_pct", "qat_gain_pct", "rps_gain_pct")},
                         "correct_delta": {k: b["quality_by_type"][k][0] - a["quality_by_type"][k][0] for k in KINDS}}
    target = plan["min_memory_free_mib"]
    startup_min = {arm: min(g["free_mib_after_ready"] for g in complete["startup"].values() if g["arm"] == arm)
                   for arm in ARMS}
    memory = {arm: {"startup_min_mib": startup_min[arm],
                    "formal_min_mib": min(x["min_device_free_mib"] for x in pooled[arm].values()),
                    "sustained_min_mib": continuous[arm]["free_mib_min_all"]} for arm in ARMS}
    gate = {
        "quality": all(min(v["correct_delta"].values()) >= 0 for v in by_load.values()),
        "formal_slo": all(x["slo_passes"] == x["runs"] for x in pooled["candidate"].values()),
        "sustained_slo": all(w["slo"] for w in continuous["candidate"]["windows"]),
        "p95_gain": all(v["median_gain_pct"]["p95_gain_pct"] >= plan["min_paired_exact_gain_pct"] for v in by_load.values()),
        "memory": all(value is not None and value >= target for value in memory["candidate"].values()),
        "no_oom": not continuous["candidate"]["oom_or_cancel"],
    }
    deployment = "candidate" if all(gate.values()) else None
    return by_load, memory, gate, deployment


def main():
    complete = read(RAW / "complete.json")
    plan = read(RAW / "schedule.json")
    restored = check_restored()
    assert complete["temporary_keys_removed"]
    cleanup = (ROOT / "raw/s5-cleanup-status.log").read_text()
    assert "enterprise-rag-s5-temp" not in cleanup and "enterprise-semantic-gateway" not in cleanup
    questions = {r["question_id"]: r["question_type"] for r in rows(ROOT / "input/questions-100.jsonl")}
    seen, contexts, orders = set(), defaultdict(set), {}
    records = defaultdict(lambda: defaultdict(list))
    full = complete["formal"]
    for label, g in full.items():
        arm, seed, load_code = label.split("-")
        load = load_code[1:]
        path = RAW / "formal" / label
        order = orders.setdefault(seed, g["order"])
        audited = audit_group(path, questions, order, load, g, seen, contexts,
                              expected_worker=plan["arms"][arm]["worker"])
        clean = g | {"engine": {k: (v | {"mean_ms": None} if isinstance(v, dict) and
                                    v["mean_ms"] is not None and v["mean_ms"] < 0 else v)
                                for k, v in g["engine"].items()}}
        records[arm][load].append((audited, clean, path))
    assert len(full) == 12 and sum(g["requests"] for g in full.values()) == 1200
    formal_success = len(seen)
    pooled = {arm: {load: summary(*zip(*group, strict=True)) for load, group in v.items()}
              for arm, v in records.items()}
    continuous = {arm: sustained(RAW / "stability" / f"sustain-{arm}-c20", arm, plan,
                                 complete["stability"][arm], questions, seen, contexts) for arm in ARMS}
    by_load, memory, gate, deployment = compare(pooled, full, complete, continuous, plan)
    changed = [q for q, digests in contexts.items() if len(digests) > 1]
    stats = {"formal_requests": 1200, "formal_success": formal_success, "formal": pooled, "formal_rounds": full,
             "paired": by_load, "stability": continuous, "startup": complete["startup"],
             "memory": memory, "gates": gate, "deployment_choice": deployment, "context_variations": changed,
             "restored": restored, "plan": plan}
    dump(REPORT / "S5-最终服务配置与稳定性统计.json", stats)
    gate_names = {"quality": "三类题质量", "formal_slo": "正式组 SLO", "sustained_slo": "持续负载 SLO",
                  "p95_gain": "两档精确题 P95 配对至少下降 10%", "memory": "设备剩余显存至少 512 MiB",
                  "no_oom": "无 OOM 或异常退出"}
    lines = [
        "# S5 最终服务配置验证与选型", "",
        f"主验证完成 1,200 个请求，成功 {formal_success} 个。两套配置在每档各回放完整 100 题三轮。"
        "同轮同题序，配置顺序轮换，每题独立新会话。连续压测采用 20 并发、每套 15 分钟闭环。",
        "", "## 选型结论", "",
        "**推荐 8 槽、vLLM 8 序列和 1024 批 Token。**" if deployment else
        "**本轮候选未通过全部部署验收，保留 SB0 作对照。**",
        "",
        "| 验收项 | 候选结果 |",
        "|---|---|",
    ]
    lines.extend(f"| {gate_names[k]} | {'通过' if ok else '未通过'} |" for k, ok in gate.items())
    lines += ["", "## 完整 100 题配对验证", "",
              "| 并发 | 配置 | 成功 | 精确／模糊／相似答对 | 精确 P95（秒） | 全部 P95（秒） | 成功 RPS | QAT | 最低剩余显存（MiB） | SLO |",
              "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for load in LOADS:
        for arm in ARMS:
            g = pooled[arm][load]
            q = "／".join(ratio(g["quality_by_type"][k]) for k in KINDS)
            lines.append(f"| {load} | {ARMS[arm]} | {g['success']}/{g['requests']} | {q} "
                         f"| {display(g['precise_p95_s'])} | {display(g['overall_p95_s'])} | {display(g['rps'])} "
                         f"| {display(g['qat_rps'])} | {display(g['min_device_free_mib'], 0)} | {g['slo_passes']}/3 |")
    for load in LOADS:
        item = by_load[load]["median_gain_pct"]
        lines.append(f"\n- {load} 并发下，候选精确题 P95 配对降幅 {item['p95_gain_pct']:+.1f}%，"
                     f"RPS 配对变化 {item['rps_gain_pct']:+.1f}%，QAT 配对变化 {item['qat_gain_pct']:+.1f}%。")
    lines += ["", "## 持续负载", "",
              "分窗以请求发起时间归属。窗口内发起的请求仍跟踪至完成，吞吐按五分钟窗口长度计算。"
              "重用题集用于稳定性测量，正式质量结果使用上方 100 题配对验证。", "",
              "| 配置 | 窗口（分钟） | 成功 | 精确 P95（秒） | 全部 P95（秒） | 成功 RPS | vLLM 等待峰值 | 最低剩余显存（MiB） | 低于 512 MiB 采样数 | SLO |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for arm in ARMS:
        for g in continuous[arm]["windows"]:
            lines.append(f"| {ARMS[arm]} | {g['minute_from']}–{g['minute_to']} | {g['success']}/{g['requests']} "
                         f"| {display(g['precise_p95_s'])} | {display(g['overall_p95_s'])} | {display(g['success_rps'])} "
                         f"| {display(g['waiting_peak'], 0)} | {display(g['free_mib_min'], 0)} "
                         f"| {g['gpu_samples_under_floor']}/{g['gpu_samples']} "
                         f"| {'通过' if g['slo'] else '未通过'} |")
    lines += ["", "## 核验与边界", ""]
    for arm in ARMS:
        g = continuous[arm]["end_to_end"]
        m = memory[arm]
        lines.append(f"- {ARMS[arm]} 持续负载成功 {g['success']}/{g['requests']}。"
                     f"启动后、正式配对、持续负载的最低设备剩余显存分别为 "
                     f"{display(m['startup_min_mib'], 0)}、{display(m['formal_min_mib'], 0)}、"
                     f"{display(m['sustained_min_mib'], 0)} MiB。")
    lines += [
        f"- 共核验 {len(seen)} 个成功请求的新会话，同题上下文指纹变化 {len(changed)} 道。"
        "沿用冻结评分，Q047 的已知偏差按同口径处理。",
        "- 设备显存按约一秒采样，包含同机其他进程。RAG、模型精度、生成设置、API 接入及应用准入固定。"
        "报告保留逐轮指标、失败情况和显存极值。",
        "- 实验结束后已核验 Celery 恢复为 6 槽，API 保持单进程、10 个连接，测试应用沿用原准入配置。",
        "",
    ]
    (REPORT / "S5-最终服务配置验证与选型.md").write_text("\n".join(lines), encoding="utf-8")
    if deployment:
        dump(REPORT / "S5-最终服务配置.json", {"selected": plan["arms"][deployment], "api_workers": 1,
                                               "worker_connections": 10, "app_active_limit": None,
                                               "celery_prefetch": 1, "applied_to_deployment": False})
    print(json.dumps({"formal_success": formal_success,
                      "sustained": {arm: v["end_to_end"]["requests"] for arm, v in continuous.items()},
                      "deployment": deployment, "gates": gate}, ensure_ascii=False))


if __name__ == "__main__":
    main()
