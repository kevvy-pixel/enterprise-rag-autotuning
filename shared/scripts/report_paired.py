import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sec(value):
    return "未测" if value is None else f"{value / 1000:.2f}"


def rps(value):
    return "未测" if value is None else f"{value:.3f}"


def pct(value):
    return "未测" if value is None else f"{value * 100:.2f}%"


def pp(value):
    return f"{value * 100:+.2f}pp"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    final = json.loads((output_root / "paired-summary.json").read_text(encoding="utf-8"))
    validation = json.loads((output_root / "delivery-validation.json").read_text(encoding="utf-8"))
    state = json.loads((output_root / "run-state.json").read_text(encoding="utf-8"))
    performance_rows = []
    type_rows = []
    for key, pair in final["pairs"].items():
        label = key.replace("candidate-", "")
        for method in ("B1", "candidate"):
            value = pair[method]
            summary = value["summary"]
            slo = value["slo"]
            performance_rows.append(
                f"| {label} | {method} | {summary['actual_peak_in_flight']} | {summary['succeeded']}/{summary['failed']}/{summary['timeouts']}/{summary['unsent']} | "
                f"{pct(summary['failure_rate'])} | {sec(summary['latency_ms']['first_text']['p95'])} | {sec(summary['latency_ms']['complete']['p95'])} | "
                f"{rps(slo['slo_successful_rps'])} | {summary['run_finished']}/{summary['sample_complete']}/{slo['feasible']} |"
            )
        for kind in ("precise", "fuzzy", "similar"):
            baseline = pair["B1"]["summary"]["by_type"][kind]
            candidate = pair["candidate"]["summary"]["by_type"][kind]
            type_rows.append(
                f"| {label} | {kind} | {pct(baseline['evidence_coverage'])} | {pct(candidate['evidence_coverage'])} | {pp(candidate['evidence_coverage'] - baseline['evidence_coverage'])} | "
                f"{pct(baseline['answer_accuracy'])} | {pct(candidate['answer_accuracy'])} | {pp(candidate['answer_accuracy'] - baseline['answer_accuracy'])} |"
            )
    selection = final["selection"]
    text = f"""# EnterpriseRAG 最终选型配对复测报告

## 配对范围与口径

- 候选正式结果冻结为 `{final['candidate_official_root']}`，本轮未覆盖或重新生成候选六组；B1 在本轮按相同种子和并发逐组新测。旧 B1 只作历史参考，不进入本次对比。
- 两方均使用 v1.0.1 全量 100 题、种子 4060/4061/4062、10/20 并发、Worker=6、vLLM `max-num-seqs=8`、`max-num-batched-tokens=1024`。每组均核对题目文件 SHA、洗牌后 ID 顺序和配置。
- 端到端口径统一为进入并发槽到完整 SSE EOF 的客户端单调时间；B1 的检索发生在 Dify SSE 内，候选的改写/检索发生在同一逻辑请求槽内。吞吐均按首个逻辑请求开始到最后一个逻辑请求结束计算。
- B1 每组预期 vLLM 增量 100，候选为 200。该计数用于检查编排，不作为吞吐指标。
- 运行结束、样本完整和 SLO 达标分别记录；完整一轮再按 P95 ≤ 20 秒、失败率 ≤ 5% 判定。

## 性能与失败率

表内计数依次为成功/失败/超时/未发送；达标吞吐为 20 秒内成功请求/秒。

| 种子/并发 | 方法 | 实际峰值 | 请求计数 | 失败率 | TTFT P95(s) | 完整P95(s) | 达标吞吐(req/s) | 运行结束/样本完整/SLO |
|---|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(performance_rows)}

## 按题型的证据覆盖与答案准确率

差值均为候选减 B1，正数表示候选更高。

| 种子/并发 | 题型 | B1证据覆盖 | 候选证据覆盖 | 差值 | B1答案准确率 | 候选答案准确率 | 差值 |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(type_rows)}

## 选型结论

- 候选最低达标吞吐：**{rps(selection['candidate_min_slo_rps'])} req/s**；B1 最低达标吞吐：**{rps(selection['B1_min_slo_rps'])} req/s**。
- 候选在所有配对组和题型上的证据覆盖、答案准确率均不低于 B1：`{selection['candidate_quality_no_worse_all_pairs_and_types']}`。
- 既定规则：只有候选题型质量均不劣于 B1，且最低达标吞吐不低于 B1 时才选择候选，否则保留 B1。
- 因此建议：**{selection['recommendation']}**。该结论使用本轮新 B1 和冻结的正式候选 r2，不使用旧 B1 性能数据。
- 候选原始文件在配对运行前后未变化：`{final['candidate_source_unchanged']}`。

## 原始证据与恢复

- B1 每组 `raw-audit.json` 逐题检查原始起止、SSE 内证据与评分一致性、100 次生成增量、重复题和实际峰值；候选 r2 的六组原始审计继续有效。
- 服务恢复：{json.dumps(state.get('service_restore'), ensure_ascii=False)}。初始停止的企业容器恢复停止，Worker 恢复初始值。
- 临时 API Key 剩余：{validation.get('temporary_api_tokens_remaining')}；临时网关存在：`{validation.get('temporary_gateway_present')}`。
- 交付验证：`{validation.get('passed')}`；配对原始记录、配置、评分、分组摘要、候选原始快照和文件 SHA-256 均保存在 `{output_root.relative_to(ROOT)}`。
"""
    path = output_root / "最终选型配对复测报告.md"
    path.write_text(text, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
