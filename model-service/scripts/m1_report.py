import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/M1"
REPORT = ROOT / "reports"


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]


result = json.loads((REPORT / "M1-分组结果.json").read_text(encoding="utf-8"))
groups, flagged = [], []
for folder in sorted(p for p in RAW.iterdir() if (p / "summary.json").is_file()):
    g = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    a = rows(folder / "requests.jsonl")
    assert len({r["question_id"] for r in a}) == len(a) == 100
    assert all(r["expected_input_tokens"] == r["input_tokens"] and r["output_tokens"] == 1 for r in a)
    assert g["actual_peak"] == g["concurrency"]
    g["label"] = folder.name
    g["client_complete_mean_ms"] = mean(r["latency_ms"] for r in a)
    if g["engine"]["engine_ttft"]["mean_ms"] > g["client_complete_mean_ms"] + 25:
        flagged.append(g)
    groups.append(g)
assert len(groups) == len(result["groups"]) and result["formal_requests"] == 100 * len(groups)


def mid(pool, read):
    return median(read(row) for row in pool)


def one(g):
    engine = g["engine"]
    hit = engine["prefix_hit_percent_blocks"]
    return (f"{g['client_ttft_p95_ms']:.1f} | {engine['engine_ttft']['mean_ms']:.1f} | "
            f"{engine['prefill']['mean_ms']:.1f} | {engine['queue']['mean_ms']:.1f} | "
            f"{g['logical_input_tps']:.0f} | {'无' if hit is None else f'{hit:.1f}%'}")


lines = ["# M1 Prefill 真实 Prompt 直连筛查", "",
         f"共完成 **{result['formal_requests']:,}** 次正式请求，每组 100 道 M0 实际 Prompt，输出固定为 1 Token。"
         "复用 Qwen3-1.7B、FP16、Eager、最大序列数 8、模型窗口 4096 和相同聊天模板。"
         "全部输入 Token 数逐题匹配 M0。这是模型直连的分离实验，实际 Dify 工作流和部署配置未改动。", "",
         "## 批 Token 预算", "",
         "| 并发 | 批 Token 预算 | 客户端 TTFT P95（ms） | 引擎平均 Prefill（ms） | 引擎平均排队（ms） | 逻辑输入 Token/s | 峰值显存（MiB） |",
         "|---:|---:|---:|---:|---:|---:|---:|"]
grid = {}
for c in (10,20):
    grid[c] = {}
    for budget in (512,1024,2048):
        part = [g for g in groups if g["label"].startswith(f"batch{budget}-c{c}-")]
        assert len(part) == 2
        grid[c][budget] = dict(p95=mid(part, lambda g:g["client_ttft_p95_ms"]),
                               prefill=mid(part, lambda g:g["engine"]["prefill"]["mean_ms"]),
                               queue=mid(part, lambda g:g["engine"]["queue"]["mean_ms"]),
                               tps=mid(part, lambda g:g["logical_input_tps"]),
                               peak=max(g["gpu_peak_mib"] for g in part))
        g = grid[c][budget]
        lines.append(f"| {c} | {budget} | {g['p95']:.1f} | {g['prefill']:.1f} | {g['queue']:.1f} | "
                     f"{g['tps']:.0f} | {g['peak']} |")
lines += ["", "表中各延迟和吞吐值为两个种子的组指标中位数。逻辑输入吞吐按送入的 Prompt Token 总量计算。", "",
          "## Prefix Cache", "",
          "| 并发 | 组别 | 客户端 TTFT P95（ms） | 引擎 TTFT 均值（ms） | Prefill 均值（ms） | 排队均值（ms） | 逻辑输入 Token/s | 引擎缓存块命中率 |",
          "|---:|---|---:|---:|---:|---:|---:|---:|"]
for c in (10,20):
    order = (f"batch1024-c{c}-seed4060", f"cache-c{c}-cold_first_pass", f"cache-c{c}-warm_identical_pass")
    for label, key in zip(("关闭", "开启，冷启动首遍", "开启，同题紧接复播"), order):
        g = next(g for g in groups if g["label"] == key)
        lines.append(f"| {c} | {label} | {one(g)} |")
lines += ["", "每档缓存冷启动前独立重启引擎。首遍内依然可能复用其他请求已建立的公共前缀。"
          "热缓存是同样 100 个 Prompt 紧接复播的条件，用于观察可复用上限。缓存命中按 vLLM 查询块统计。", "",
          "## Chunked Prefill 与计时说明", ""]
check = result["chunked_feasibility"]
if check["available"]:
    lines += ["4096 Token 预算下，同一引擎和批预算做关闭／开启对照。", "",
              "| 并发 | 状态 | 客户端 TTFT P95（ms） | 引擎 TTFT 均值（ms） | Prefill 均值（ms） | 排队均值（ms） | 逻辑输入 Token/s | 缓存命中 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for c in (10,20):
        for state in ("off", "on"):
            g = next(g for g in groups if g["label"] == f"chunked-{state}-b4096-c{c}")
            lines.append(f"| {c} | {state} | {one(g)} |")
else:
    lines.append(f"4096 Token 预算下关闭 Chunked Prefill 未通过当前引擎核验。日志见 `raw/M1/startup/{check['startup_log']}`。该档未进入性能表。")
if flagged:
    lines += ["", "下列组的引擎 TTFT 均值高于客户端完整响应均值，原始数据保留，选型以客户端 TTFT P95、Prefill 和资源统计为主。",
              "", *[f"- {g['label']}：模型 TTFT {g['engine']['engine_ttft']['mean_ms']:.1f} ms，"
                     f"客户端完整响应均值 {g['client_complete_mean_ms']:.1f} ms。" for g in flagged]]
lines += ["", "本阶段只输出 1 Token，未重新给完整答案评分，也未改变 RAG 配置。"
          "候选后续应保持相同生成策略做 Decode 或 Dify 全链路验证。", ""]
(REPORT / "M1-Prefill专项报告.md").write_text("\n".join(lines), encoding="utf-8")
(REPORT / "M1-审计摘要.json").write_text(json.dumps(
    dict(batch_summary=grid, flagged_engine_ttft=[g["label"] for g in flagged],
         formal_requests=result["formal_requests"], chunked=check), ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(dict(grid=grid, flagged=[g["label"] for g in flagged], chunked=check), ensure_ascii=False, indent=2))
