import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
stats = json.loads((REPORT / "M0-详细统计.json").read_text(encoding="utf-8"))
env = json.loads((ROOT / "raw/environment.json").read_text(encoding="utf-8"))
cleanup = (ROOT / "raw/cleanup-status.log").read_text(encoding="utf-8")
quality = ("precise", "fuzzy", "similar")
total = sum(g["requests_succeeded"] for g in stats["by_concurrency"].values())

lines = [
    "# M0 模型层基线与耗时剖析", "",
    f"正式请求 {total}/600 成功。Dify Worker 固定为 6，整组 SLO 为 P95 ≤20 秒、失败率 ≤5%。",
    f"Qwen3-1.7B，vLLM {env['vllm']}，CUDA（PyTorch 构建）{env['cuda_torch']}，{env['host_gpu']}。", "",
    "RAG 使用 320/32 语义索引、单查询、关闭重排、K=8。每题新会话，SSE 流式，完整 100 题。"
    "每档并发各三轮，共 600 条正式请求，另有 18 条暖机请求。"
    "正式组先后次序为 10/20、20/10、10/20，各并发档复用同种子的题序。", "",
    "模型设置为 half、Eager、最大序列数 8、批 Token 预算 1024、模型窗口 4096、显存目标 0.65、"
    "Prefix Cache 关闭、Chunked Prefill 开启，答案温度 0、上限 256 Token。启动命令、文件哈希和 Dify 工作流指纹见原始记录。", "",
    "## 端到端基线", "",
    "| 并发 | 精确答对 | 模糊答对 | 改写答对 | 精确 P95（秒） | 整组 P95（秒） | RPS | 输出 Token/s | SLO |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---|",
]
for c, g in stats["by_concurrency"].items():
    answer = " | ".join(f"{g['correct'][t]}/{30 if t == 'similar' else 135}" for t in quality)
    lines.append(f"| {c} | {answer} | {g['exact_p95']:.2f} | {g['overall_p95']:.2f} | "
                 f"{g['rps']:.3f} | {g['output_tps']:.2f} | {'通过' if g['all_slo'] else '未通过'} |")
lines += ["", "答对数跨三轮合计。P95 每轮先独立计算，其余性能列均取三轮中位数。", "",
          "## 耗时分段与资源", "",
          "| 并发 | 客户端 TTFT | 发往 Dify 至收到工作流开始事件 | 模型 TTFT | 模型等待 | Prefill | Decode | 引擎 ITL | GPU 峰值显存 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for c, g in stats["by_concurrency"].items():
    keys = ("client_ttft_ms", "dify_start_gap_ms", "engine_ttft_ms", "engine_queue_ms",
            "engine_prefill_ms", "engine_decode_ms", "engine_itl_ms")
    vals = " | ".join(f"{g[k]:.2f} ms" for k in keys)
    lines.append(f"| {c} | {vals} | {g['peak_gpu_mib']:.0f} MiB |")
lines += [
    "", "耗时表先对单轮取平均，再取三轮中位数。引擎值来自同一正式窗口的计数器和直方图差分，"
    "用请求数和输入／输出 Token 总数与 Dify 日志交叉核对。以上时间来自不同测量边界，不能作为逐请求的可加分解。"
    "Dify 区间含事件传递，尚无独立计时能将其全量归因给 Worker 队列。GPU 显存为同机设备总量，包含其他进程占用。", "",
    "## M1 输入", "",
    f"从 Dify LLM 节点收集并校验了 {stats['captured_stable_prompts']} 道题的稳定 Prompt。"
    "同题在各轮的可用 Prompt 消息、上下文哈希保持一致才纳入后续工作集。重放时保留结构化角色消息和原模型聊天模板，"
    "先核对输入 Token 数。模型直连用于定位加速潜力，统一用 Dify 路径复核应用收益。", "",
    "从基线看，首先做真实长度下的小规模 Prefill 对照，再关注 Decode 和批调度。"
    "端到端首字延迟的主要差距出现在模型服务之前的可观测区间。当前阶段 Worker 固定 6，服务层调参仍留待模型层验证结束。", "",
    "正式运行前修正了启动脚本行尾，并为临时网关补齐 Dify API 的只读存储挂载。两次失败暖机均留档，未计入正式请求。"
    "临时应用凭据、网关和本轮启动的模型依赖均已清理，详见 raw 中的完成与清理记录。", ""
]
(REPORT / "M0-基线与性能剖析.md").write_text("\n".join(lines), encoding="utf-8")
