import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
DATA = json.loads((OUT / "阶段四-分组与验收.json").read_text(encoding="utf-8"))
LABEL = {"B1": "B1", "uniform": "调优统一配置", "oracle": "理想路由"}
load = DATA["by_load"]
gates = DATA["routing_gates"]
passed = all(g["oracle_slo"] and g["oracle_quality_vs_uniform"] and g["oracle_quality_vs_B1"]
             for g in gates.values()) and (all(g["latency_path"] for g in gates.values())
                                          or all(g["fuzzy_quality_path"] for g in gates.values()))

lines = ["# Task-aware RAG 阶段四 · 统一配置与理想路由", "",
         "2026-12-15 · 10/20 并发分别评估 · Worker 固定为 6", "",
         "理想路由通过阶段五晋级条件。" if passed else
         "**理想路由未达到阶段五晋级条件。**", "",
         "## 完整 100 题回放", "",
         "| 并发 | 方案 | 模糊答对 | 精确答对 | 改写答对 | 精确 P95（秒） | 整组 P95（秒） | RPS | QAT | 失败数 |",
         "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for c, options in load.items():
    for a, g in options.items():
        quality = " | ".join(f"{g[t]['correct']}/{g[t]['n']}" for t in ("fuzzy", "precise", "similar"))
        lines.append(f"| {c} | {LABEL[a]} | {quality} | {g['exact_p95_median']:.2f} | "
                     f"{g['overall_p95_median']:.2f} | {g['rps']:.3f} | {g['qat']:.3f} | {g['failures']} |")
lines += ["", "准确率跨三轮合计。P95 先在单轮内对成功请求计算，再取三轮中位数。RPS 与 QAT 用合计计数除以合计运行窗口。", "",
          "## 理想路由相对调优统一配置", "",
          "| 并发 | 精确答对数变化（按种子） | 模糊答对数变化（按种子） | 精确 P95 配对降幅中位数 | 通过整组 SLO |",
          "|---:|---|---|---:|---|"]
for c, g in gates.items():
    exact = "、".join(f"{n:+}" for n in g["exact_gains"])
    fuzzy = "、".join(f"{n:+}" for n in g["fuzzy_gains"])
    lines.append(f"| {c} | {exact} | {fuzzy} | {g['median_exact_p95_reduction']:+.1%} | "
                 f"{'是' if g['oracle_slo'] else '否'} |")
lines += ["", "降幅为正表示延迟缩短。按冻结协议，两档都需通过质量和 SLO，且都达到至少 10% 的精确题 P95 降幅并守住模糊题质量，或模糊题每档至少两轮各多答对一道且精确题延迟不恶化。", "",
          "## 方法与范围", "",
          "- 每个方案在每档并发下用三套题序回放全部 100 道 v1.0.1 题。三方案同块共用题序，组序轮换。正式请求 1,800 次，54 次暖机在正式窗口外。",
          "- 调优统一配置为 320/32、单查询语义检索、关闭重排、最终 K=8。理想路由仅为精确题加重排，Similar 采用原题标签，标签仅供请求前选路径。",
          "- 所有请求从并发槽开始计时，含检索、重排、排队和输出流。正式阶段未引入实际分类器。轮次用于复测同一负载，证据范围限于这套既有题目。",
          "- 逐组统计、完整覆盖率、Similar 父题正确而改写错误的题目以及逐请求结果可在附表复核。"]
(OUT / "阶段四-统一配置与理想路由报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
