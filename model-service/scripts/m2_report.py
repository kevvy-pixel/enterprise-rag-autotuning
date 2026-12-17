import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/M2"
REPORT = ROOT / "reports"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def middle(groups, field):
    values = [g[field] for g in groups if g[field] is not None]
    return median(values) if len(values) == len(groups) and values else None


def form(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "无"


results = read(REPORT / "M2-分组结果.json")
plan = read(RAW / "plan.json")
groups = results["groups"]
pairs = {}
for g in groups:
    folder = RAW / g["label"]
    prompt_ids = {r["id"] for r in plan["selected"]}
    log = [json.loads(line) for line in (folder / "requests.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert g["success"] == len(log) == len(prompt_ids) == 24
    assert {r["question_id"] for r in log} == prompt_ids and g["actual_peak"] == g["concurrency"]
    assert all(r["input_tokens"] == r["expected_input_tokens"] and r["output_tokens"] == g["requested_output"] for r in log)
    key = (g["seed"], g["concurrency"], g["requested_output"])
    order = read(folder / "planned-order.json")
    if key not in pairs:
        pairs[key] = order
    assert pairs[key] == order

startup = results["startup"]["graph"]
graph_enabled = startup["supported"]
tokens = [q["tokens"] for q in plan["selected"]]
lines = ["# M2 Decode 专项 · Eager 与 CUDA Graph", "",
         f"正式请求 **{results['formal_requests']}** 条。每组 24 道真实 Prompt，"
         f"输入 {min(tokens)}–{max(tokens)} Token。使用 ignore_eos 固定生成 32、128、256 Token，"
         "对 10／20 并发分别做两个题序种子。每组先发两条独立暖机请求。", "",
         "模型服务参数只改变 GPU 执行模式。Qwen3-1.7B、vLLM V1、FP16、最大序列数 8、批 Token 预算 1024、"
         "显存目标 0.65、Prefix Cache 关闭及 Chunked Prefill 开启均保持相同。两组都使用冻结的聊天模板。", ""]
if graph_enabled:
    lines += ["**CUDA Graph 已成功捕获并进入正式对照。**", "",
              "原镜像缺少 C 编译器，补齐后还需为 WSL 已有的 libcuda.so.1 提供链接器的 libcuda.so 名称。"
              "使用一次性容器修复依赖，未替换原容器或宿主显卡驱动。",
              "补测与 Eager 分块先后执行。双方使用同一基础镜像、权重和参数，但补测容器增加了编译工具链，"
              "未按预定交叉模式顺序运行。结果用于筛选候选。", ""]
else:
    lines += [f"**CUDA Graph 未进入正式对照。** {startup.get('reason', '')}。"
              f"启动证据见 `raw/M2/startup/{startup['log']}`。", ""]
lines += ["| 并发 | 输出 Token | 模式 | 客户端 TPOT（ms） | 引擎 ITL（ms） | 输出 Token/s | 完整响应 P95（s） | GPU 峰值（MiB） |",
          "|---:|---:|---|---:|---:|---:|---:|---:|"]
by_group = {}
contrasts = {}
for c in (10,20):
    contrasts[c] = {}
    for n in (32,128,256):
        available = {}
        for mode in ("eager","graph"):
            subset = [g for g in groups if (g["mode"],g["concurrency"],g["requested_output"]) == (mode,c,n)]
            if not subset:
                continue
            assert len(subset) == 2
            values = {key:middle(subset, key) for key in ("client_tpot_ms", "engine_itl_ms", "output_throughput",
                                                         "full_p95_ms", "client_ttft_p95_ms")}
            values["gpu_peak_mib"] = max(g["gpu_peak_mib"] for g in subset if g["gpu_peak_mib"] is not None)
            available[mode] = subset
            by_group[f"{mode}-c{c}-out{n}"] = values
            display = "Eager" if mode == "eager" else "CUDA Graph"
            lines.append(f"| {c} | {n} | {display} | {form(values['client_tpot_ms'])} | {form(values['engine_itl_ms'])} | "
                         f"{form(values['output_throughput'],1)} | {form(values['full_p95_ms']/1000)} | "
                         f"{form(values['gpu_peak_mib'],0)} |")
        if "graph" in available:
            a,b = (sorted(available[m], key=lambda g:g["seed"]) for m in ("eager","graph"))
            contrasts[c][n] = {
                "paired_tpot_reduction_pct": median(100*(x["client_tpot_ms"]-y["client_tpot_ms"])/x["client_tpot_ms"]
                                                    for x,y in zip(a,b)),
                "paired_output_gain_pct": median(100*(y["output_throughput"]/x["output_throughput"]-1)
                                                 for x,y in zip(a,b)),
                "paired_full_p95_reduction_pct": median(100*(x["full_p95_ms"]-y["full_p95_ms"])/x["full_p95_ms"]
                                                        for x,y in zip(a,b))}
lines += ["", "性能列为两轮的组指标中位数。TPOT 按客户端首末文本间隔除以输出 Token 数减一后，在组内逐请求平均。"
          "引擎 ITL 取逐 Token 直方图差分并核验间隔样本数。GPU 峰值取两轮采样最大值，含同机其他 GPU 开销。", ""]
if graph_enabled:
    lines += ["## 配对收益", "",
              "| 并发 | 输出 Token | TPOT 降幅 | 输出吞吐增幅 | 完整 P95 降幅 |",
              "|---:|---:|---:|---:|---:|"]
    for c, values in contrasts.items():
        for n,g in values.items():
            lines.append(f"| {c} | {n} | {g['paired_tpot_reduction_pct']:+.1f}% | {g['paired_output_gain_pct']:+.1f}% | "
                         f"{g['paired_full_p95_reduction_pct']:+.1f}% |")
lines += ["", "这是固定输出长度的模型直连筛查。未用这些输出评分，也未修改 Dify、RAG 或发布配置。"
          "自然输出下的质量与端到端收益留给候选复测。未启用投机解码或更换 Attention Backend。", ""]
(REPORT / "M2-Decode专项报告.md").write_text("\n".join(lines), encoding="utf-8")
summary = {"requests": results["formal_requests"], "graph_enabled": graph_enabled, "contrasts": contrasts, "cells": by_group}
(REPORT / "M2-审计摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
