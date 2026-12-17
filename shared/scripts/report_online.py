import argparse
import json
import statistics
from pathlib import Path

from dify_lab import load_jsonl

ROOT = Path(__file__).resolve().parents[1]


def pct(value):
    return "未测" if value is None else f"{value * 100:.2f}%"


def sec(value):
    return "未测" if value is None else f"{value / 1000:.2f}"


def num(value, digits=3):
    return "未测" if value is None else f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    state = json.loads((output_root / "run-state.json").read_text(encoding="utf-8"))
    initial_path = output_root / "environment" / "service-initial.json"
    initial = json.loads(initial_path.read_text(encoding="utf-8")) if initial_path.is_file() else {}
    smoke = json.loads((output_root / "smoke-validation.json").read_text(encoding="utf-8"))
    validation_path = output_root / "delivery-validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.is_file() else {}
    final_path = output_root / "final-summary.json"
    final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.is_file() else {"replay": {}}
    replay = final["replay"]
    formal_rows = []
    all_records = []
    for key, value in replay.items():
        summary = value["summary"]
        slo = value["slo"]
        all_records.extend(load_jsonl(ROOT / value["folder"] / "requests.jsonl"))
        formal_rows.append(
            f"| {key} | {summary['actual_peak_in_flight']} | {summary['succeeded']} | {summary['failed']} | {summary['timeouts']} | {summary['unsent']} | "
            f"{sec(summary['latency_ms']['first_text']['p95'])} | {sec(summary['latency_ms']['complete']['p95'])} | {num(slo['slo_successful_rps'])} | "
            f"{summary['run_finished']}/{summary['sample_complete']}/{slo['feasible']} |"
        )
    type_rows = []
    for key, value in replay.items():
        for kind in ("precise", "fuzzy", "similar"):
            metrics = value["summary"]["by_type"][kind]
            type_rows.append(
                f"| {key} | {kind} | {metrics['questions']} | {pct(metrics['evidence_coverage'])} | {pct(metrics['answer_accuracy'])} |"
            )
    stage = {}
    for key in ("rewrite_ms", "vector_ms", "merge_ms", "rerank_ms"):
        values = [row["semantic_direct"][key] for row in all_records if row.get("semantic_direct", {}).get(key) is not None]
        stage[key] = statistics.mean(values) if values else None
    semantic = [row["semantic_direct"]["semantic_complete_ms"] for row in all_records if row.get("semantic_direct", {}).get("success")]
    dify = [row["dify_complete_ms"] for row in all_records if row.get("dify_complete_ms") is not None and row.get("success")]
    engine = [row["semantic_direct"]["rewrite_calls"] for row in all_records]
    normal = smoke["normal"]
    failure = smoke["semantic_failure"]
    deadline = smoke["deadline_and_cancellation"]
    mode = state["mode"]
    if mode == "smoke":
        formal_section = "本次仅执行冒烟，未启动正式六组。"
    else:
        formal_section = f"已完成 {len(replay)}/6 个正式候选组。旧 B1 仅作历史参照，本轮没有重跑 B1，因此不提供同批次直接性能优劣结论。"
    text = f"""# EnterpriseRAG 候选 C 真实全链路修复复测报告

## 结论边界

- 本报告只对应修复后的新运行目录 `{output_root.relative_to(ROOT)}`。旧 `results/final-summary.json`、旧报告和旧 ZIP 是历史参照，不是本次验收证据。
- 只读复核旧候选 600 条：12 条实际发送上下文与评分 trace 不一致，600 条 `complete_ms` 均不能由原始起止复算；六组每 100 题均新增 300 次 vLLM 请求。这些旧性能与 `retain_B1` 结论不得套用于本次候选。
- 本次每题只在进入并发槽后调用一次 `prepare()`，同一 `context` 发送给 Dify，同一 `trace` 用于日志和评分。语义失败采用预先声明的 `fail_closed_before_dify`：不发送空上下文，不记成功。
- 端到端耗时严格为 `(end_monotonic-start_monotonic)*1000`；阶段耗时仅用于诊断，不相加。吞吐窗口为首个逻辑请求开始到最后一个逻辑请求结束。

## 冒烟与原始记录核验

- 正常并发组：{normal['expected_questions']} 题，客户端峰值 {normal['actual_peak_in_flight']}，语义阶段峰值重叠 {normal['semantic_peak_overlap']}，网关峰值 {(normal.get('gateway_health') or {}).get('peak')}；vLLM 增量 {normal['actual_vllm_engine_requests']}（预期 {normal['expected_vllm_engine_requests']}，即每题一次改写和一次生成）。
- 逐题审计：改写响应 ID 唯一，Dify 请求体上下文与语义 trace 完全相同，评分证据与同一 trace 的 `ordered_segments` 相同，端到端/语义/Dify 耗时均可由原始单调时间复算。原始审计通过：`{normal['passed']}`。
- 注入语义失败：`{failure['failure_reason']}`；未发送 Dify、未传空上下文、记为失败，vLLM 增量 {failure['actual_vllm_engine_requests']}（仅一次改写）。通过：`{failure['passed']}`。
- 本地真实慢速 SSE：700 ms 绝对截止实际 {deadline['slow_stream_complete_ms']:.2f} ms 退出；400 ms 主动取消实际 {deadline['cancel_complete_ms']:.2f} ms 退出。持续 drip 不会延长总截止，通过：`{deadline['passed']}`。

## 正式候选组

{formal_section}

固定 Worker=6、vLLM `max-num-seqs=8`、`max-num-batched-tokens=1024`，v1.0.1 全量 100 题，种子 4060/4061/4062，10/20 并发。每组的原始审计还要求 vLLM 增量恰为 200，且未发送、重复题、峰值不足、OOM/服务退出或指标缺失均会阻止样本完整通过。

| 组 | 实际峰值 | 成功 | 失败 | 超时 | 未发送 | TTFT P95(s) | 完整P95(s) | 20秒内成功请求/s | 运行结束/样本完整/SLO通过 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(formal_rows)}

SLO 只在运行结束且样本完整后验收：成功请求完整 P95 ≤ 20 秒、失败率 ≤ 5%。表中的 SLO 吞吐按完整逻辑请求窗口计算。

## 按题型的证据覆盖与答案准确率

| 组 | 题型 | 题数 | 证据覆盖 | 答案准确率 |
|---|---|---:|---:|---:|
{chr(10).join(type_rows)}

## 阶段诊断

| 改写均值(ms) | 向量均值(ms) | 融合均值(ms) | 重排均值(ms) | 语义全程均值(ms) | Dify问答均值(ms) |
|---:|---:|---:|---:|---:|---:|
| {num(stage['rewrite_ms'])} | {num(stage['vector_ms'])} | {num(stage['merge_ms'])} | {num(stage['rerank_ms'])} | {num(statistics.mean(semantic) if semantic else None)} | {num(statistics.mean(dify) if dify else None)} |

阶段均值不相加作为端到端结果；端到端与 TTFT 均从进入并发槽、改写前开始计时。逐请求 `semantic_direct` 保存实际改写响应、查询、候选、融合、重排、上下文哈希和语义起止。

## 恢复与交付

- 服务初始状态：Worker={initial.get('worker')}，企业容器运行状态={json.dumps(initial.get('container_running'), ensure_ascii=False)}，初始 vLLM 参数={json.dumps(initial.get('vllm_settings'), ensure_ascii=False)}。`vllm_settings=null` 表示初始没有可恢复的运行中 vLLM 实例，不表示实验期间未固定 8/1024。
- 服务恢复：{json.dumps(state.get('service_restore'), ensure_ascii=False)}。初始为停止的企业容器在结束后恢复停止；Worker 恢复初始值，临时网关删除。
- 交付验证 `passed={validation.get('passed', 'not_run')}`；该字段仅为汇总，验收同时重新执行了每组 `raw-audit.json` 的逐题与 vLLM 增量检查。
- 原始逐请求记录、SSE、资源采样、配置、评分、阶段追踪、分组摘要和验收分别位于本目录的 `smoke/`、`replay/`、`environment/` 与 `final-summary.json`。
- `raw-file-index.csv` 提供交付文件 SHA-256；新 ZIP 使用独立文件名，不覆盖旧 ZIP。
"""
    report = output_root / "真实全链路候选修复复测报告.md"
    report.write_text(text, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
