# 本地复现

本仓库保留实验脚本和阶段汇总。脚本按原实验保持显式的题集 SHA-256、工作流提示词指纹、启动参数校验和请求计时边界。需要一个隔离的 Dify 实验环境、原实验输入及模型文件。快速更换其他数据集时，应先定义新的对照及评分标准，再同步更新对应固化检查。

## 1. 准备环境

1. 使用 Linux 或 WSL2、Python 3.12、Docker Compose v2、可供容器访问的 NVIDIA GPU。原实验使用 Dify 1.20.0、vLLM 0.8.5.post1、Qwen3-1.7B。可从 [Dify 1.20.0](https://github.com/langgenius/dify/tree/1.20.0/docker)、[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 获取上游组件。M3 的 INT8 权重来源为 [GPTQ INT8 固定版本](https://huggingface.co/Qwen/Qwen3-1.7B-GPTQ-Int8/tree/382fed3fa21d1a7e837b42a500564a0c4be4f060)。
2. 准备两个已发布的测试应用。B1 使用 Dify 原生语义检索。候选为接收文本输入 retrieved_context 的 Chatflow，提示词、温度 0、最大输出 256 固定。配置两套已索引的知识库及原题检索条件。将本机应用、工作流、索引 ID 填入 config.example.json 的副本。
3. Docker 环境需要与实验拓扑对应。Dify 入口为本机 8080、vLLM 为 8000，Docker 网络为 dify_default。实验服务容器名称在对应 bootstrap 中可查。准备模型挂载卷 enterprise-rag-qwen-cache，容器内目录 /opt/rag-qwen 含模型、聊天模板和运行环境。准备 embedding 和 reranker 容器，后者用于早期 RAG 对照。
4. 实验脚本会检查运行中的容器，并可能创建或重启实验服务、临时 API 凭据、Worker 配置或测试应用级准入值。运行目标应为你控制的隔离实验实例。

## 2. 生成实验目录

    cp config.example.json lab.local.json
    # Edit lab.local.json with the IDs and paths for your lab.
    python3 tools/prepare_runtime.py --config lab.local.json --output ../enterprise-rag-runtime
    cd ../enterprise-rag-runtime
    python3 -m pip install -r requirements.txt

程序把本机元数据代入公开版本中的配置占位符，保持源代码目录可审阅。复现源文件随阶段保留旧版和新版的 stage3_run.py。前者用于 RAG 历史轨迹，后者用于模型与服务层实验。

| 私有输入 | 运行目录 |
|---|---|
| 题集全集、开发集、测试集 | shared/inputs/questions/questions-100.jsonl、questions-dev.jsonl、questions-test.jsonl |
| 用于模型／服务层的同一个全集 | model-service/input/questions-100.jsonl |
| 独立 28 题 | rag/outputs/阶段六-独立验证题.jsonl、model-service/input/阶段六-独立验证题.jsonl |
| RAG 历史改写与证据对照 | shared/run-02/replay/candidate-seed4060-c10/requests.jsonl |
| 生成独立 28 题所用的人工事实文件 | rag/work/stage6_facts.tsv，仅在重新生成独立题时需要 |
| 模型权重 | model-service/input/quantized，或由各启动脚本指定的 Docker 卷 |
| M1/M2/M4 等依赖的真实 Prompt | 依序执行 M0 和 m0_summarize.py 从本机实验生成 |

RAG 阶段一的探针接收一个 JSON 文件路径。该文件包含 app_id 与 questions 字段，题目行结构使用同一冻结题集。开发题与全量对照的调用参数见各入口的 argparse。

## 3. 运行入口

| 阶段 | 入口 |
|---|---|
| R1 | rag/work/stage1_snapshot.py、stage1_probe.py，在实验 API 容器的 Python 环境中执行 |
| R2 | python3 rag/work/stage2_run.py methods；另有 variants、indexes、pilot 子命令；stage2_summarize.py 聚合覆盖 |
| R3 | python3 rag/work/stage3_run.py <run-tag>；stage3_summarize.py 汇报 |
| R4 | python3 rag/work/stage4_run.py；stage4_summarize.py 和 stage4_report.py 整理结果 |
| R5 | R4 理想路由晋级条件未满足，历史实验没有真实分类器运行 |
| R6 | rag/work/stage6.py 的 freeze 和运行入口；已有冻结独立题时可回放阶段六 |
| M0–M6 | bash model-service/scripts/m0_bootstrap.sh 至 m6_bootstrap.sh；对应 report 或 summarize 计算结果 |
| S0–S5 | bash model-service/scripts/s0_bootstrap.sh 至 s5_bootstrap.sh；随后运行对应的 s0_report.py 至 s5_report.py。S0 可另调用 s0_server_join.py 执行只读数据库关联 |

运行脚本入口和精确环境校验以相应脚本为准。S5 使用完整题集配对和两套各 15 分钟持续负载。原始结果目录均为本地数据。清理时核验临时凭据、网关和实验模型容器，以及服务配置恢复。
