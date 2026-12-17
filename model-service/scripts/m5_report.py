import json
from pathlib import Path

from m5_run import BASE, KINDS, LOADS, RAW, ROOT, read

REPORT = ROOT/"reports"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def f(n, decimals=2):
    return f"{n:.{decimals}f}" if n is not None else "无"


plan=load(RAW/"plan.json")
run=load(RAW/"complete.json")
assert run["temporary_keys_removed"]
recovery_root = ROOT/"raw/M5-Graph-recovery"
recovery_file = recovery_root/"complete.json"
supplemental = load(recovery_file) if recovery_file.is_file() else None
dify_index = [(n,RAW,BASE) for n in run["dify"]]
if supplemental:
    run["direct"].update(supplemental["direct"])
    run["startup"].update(supplemental["startup"])
    for n,g in supplemental["dify"].items():
        label = n+"-retest" if n==BASE else n
        run["dify"][label]=g
        dify_index.append((label,recovery_root,BASE))
audits={}
reported=[]

# Audit context identity and evidence between full-workflow arms.
for label, source, ref_arm in dify_index:
    groups=run["dify"][label]
    origin=label.removesuffix("-retest")
    audits[label]={}
    for c in LOADS:
        g=groups[str(c)]
        ref = (supplemental["dify"][ref_arm] if source == recovery_root else run["dify"][ref_arm])[str(c)]
        assert g["order"]==ref["order"] and len(g["order"])==100
        root=source/"dify"
        a={r["question_id"]:r for r in read(root/f"{BASE}-c{c}/full/requests.jsonl")}
        b={r["question_id"]:r for r in read(root/f"{origin}-c{c}/full/requests.jsonl")}
        assert set(a)==set(b) and len(a)==100
        matched=sum(bool(a[q]["trace"] and b[q]["trace"]) and
                    a[q]["trace"]["context_sha256"]==b[q]["trace"]["context_sha256"] for q in a)
        quality={k:g["counts"][k]-ref["counts"][k] for k in KINDS}
        eligible=matched==100 and g["slo"] and min(quality.values())>=0
        audits[label][c]=dict(context_matches=matched, quality_change=quality, eligible=eligible,
                             exact_p95_reduction_pct=(1-g["precision_p95"]/ref["precision_p95"])*100,
                             output_gain_pct=(g["output_tps"]/ref["output_tps"]-1)*100)
    if origin!=BASE and all(g["eligible"] for g in audits[label].values()):
        reported.append(label)

direct_count=sum(x["requests"] for groups in run["direct"].values() for x in groups.values())
full_count=sum(x["requests"] for groups in run["dify"].values() for x in groups.values())
lines=[
    "# M5 推理参数联合搜索", "",
    f"完成 {direct_count} 条模型直连筛查与 {full_count} 条 Dify 全链路复核。"
    "工作负载使用同一版冻结题集与原提示词，自然输出上限 256 Token，Prefix Cache 关闭、Chunked Prefill 开启，"
    "GPU 使用目标 0.65。Dify 全链路使用 320/32、单次语义查询、关闭重排、K=8 和 Worker=6。", "",
    "## 直连筛查", "",
    "选取 24 道来自开发部分的真实 Prompt。包含精确 10、模糊 10、似题 4。同一档并发各配置使用相同题序。"
    "每组额外两道暖机题，暖机从统计窗口剔除。原生 FP16 测 4/8/12 序列与 1024/2048 批预算交叉矩阵，"
    "INT8 选取两组调度设置，CUDA Graph 在 8 序列下比较两个预算。", "",
    "| 配置 | 10 并发 精确 P95（s） | 10 并发 输出 Token/s | 20 并发 精确 P95（s） | 20 并发 输出 Token/s | 两档合计成功 |",
    "|---|---:|---:|---:|---:|---:|"]
for n, by_load in run["direct"].items():
    low, high=(by_load[str(c)] for c in LOADS)
    lines.append(f"| {n} | {f(low['precision_p95'])} | {f(low['output_tps'],1)} | {f(high['precision_p95'])} | "
                 f"{f(high['output_tps'],1)} | {low['success']+high['success']}/48 |")
missing = [k for k,v in run["startup"].items() if not v["available"]]
if missing:
    lines += ["", "预检受限的配置在启动日志中留档。"+"、".join(missing)+"。"]
short = [r["label"] for r in run["shortlist"]]
if supplemental:
    after_retry = [r["label"] for r in supplemental["combined_top_two"]]
    lines += ["", "CUDA Graph 初始探针因临时容器的默认缓存目录权限失败。"
              "随后在可写临时缓存路径重启补测，启动和性能日志保存在 raw/M5-Graph-recovery。"
              "补测与第一批直连分块先后执行。补测后的排序前两名为 " + ("、".join(after_retry) if after_retry else "无") + "。"]
    short = list(dict.fromkeys(short+after_retry))
lines += ["", "直连入围 "+("、".join(short) if short else "无候选达到预先登记的筛查条件")+"。"
          "此处为开发题小样本，时延与吞吐仅用于缩小候选范围。", "",
          "## 完整 Dify 回放", "",
          "| 配置 | 并发 | 精确答对 | 模糊答对 | 改写答对 | 精确 P95（秒） | 整组 P95（秒） | 输出 Token/s | RPS | QAT | GPU 峰值（MiB） |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for n, by_load in run["dify"].items():
    for c,g in by_load.items():
        counts = " | ".join(str(g["counts"][kind]) for kind in KINDS)
        lines.append(f"| {n} | {c} | {counts} | {f(g['precision_p95'])} | {f(g['full_p95'])} | "
                     f"{f(g['output_tps'],1)} | {f(g['rps'],3)} | {f(g['qats'],3)} | {f(g['gpu_peak_mib'],0)} |")
lines += ["", "完整回放每配置、每档一次。精确／模糊／改写的分母依次为 45、45、10。"
          "Dify 复核以每档各题型至少达到同期 MB0 的答对数，并通过既有 SLO 为条件。"
          "完整 P95 包含 Dify 调度、检索和生成。", "",
          "通过 Dify 单轮质量及 SLO 复核的联合配置为 "+("、".join(reported) if reported else "无")+"。"
          "通过筛选的候选仍需在 M6 做多轮双并发验收。", ""]
(REPORT/"M5-推理联合搜索报告.md").write_text("\n".join(lines),encoding="utf-8")
summary={"direct_requests":direct_count,"dify_requests":full_count,"shortlist":short,"startup_missing":missing,
         "dify":run["dify"],"dify_audit":audits,"eligible_for_m6":reported}
(REPORT/"M5-分组与入围.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"direct_requests":direct_count,"dify_requests":full_count,"shortlist":short,
                  "by_load":{n:{c:{k:g[k] for k in ("counts","precision_p95","full_p95","rps","output_tps","slo","success")}
                                for c,g in r.items()} for n,r in run["dify"].items()},
                  "dify_audit":audits,"eligible_for_m6":reported},ensure_ascii=False,indent=2))
