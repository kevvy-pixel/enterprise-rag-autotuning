import argparse
import getpass
import json
import sys
from pathlib import Path

from dify_lab import load_jsonl, utc_now, write_json
from log_utils import sha256
from online_experiment import historical_reference, wait_for_console
from service_run import ServiceManager, run_concurrent_group
from v101_control import V101Console

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_ROOT = ROOT / "results" / "candidate-fixed-20261211-r2"
EXPECTED_KEYS = {f"candidate-seed{seed}-c{concurrency}" for seed in (4060, 4061, 4062) for concurrency in (10, 20)}
SERVICE_CONFIG = {"worker": 6, "max_num_seqs": 8, "max_num_batched_tokens": 1024, "gpu_memory_utilization": 0.65}


def candidate_final():
    path = CANDIDATE_ROOT / "final-summary.json"
    final = json.loads(path.read_text(encoding="utf-8"))
    validation = json.loads((CANDIDATE_ROOT / "delivery-validation.json").read_text(encoding="utf-8"))
    if not validation.get("passed"):
        raise RuntimeError("The frozen r2 candidate delivery did not pass")
    if set(final["replay"]) != EXPECTED_KEYS or final["service_config"] != SERVICE_CONFIG:
        raise RuntimeError("The frozen r2 candidate groups or service configuration do not match the paired contract")
    return final


def candidate_snapshot():
    final = candidate_final()
    files = [CANDIDATE_ROOT / "final-summary.json", CANDIDATE_ROOT / "delivery-validation.json"]
    archive = ROOT.parent / f"{ROOT.name}-candidate-fixed-20261211-r2-formal.zip"
    if archive.is_file():
        files.append(archive)
    for value in final["replay"].values():
        folder = ROOT / value["folder"]
        files.extend(folder / name for name in ("requests.jsonl", "scores.jsonl", "summary.json", "run-manifest.json", "acceptance.json", "raw-audit.json", "vllm-before.prom", "vllm-after.prom"))
    return {
        "official_candidate_root": str(CANDIDATE_ROOT.relative_to(ROOT)),
        "role": "frozen_official_candidate_results_not_repeated_or_modified",
        "service_config": final["service_config"],
        "files": {str(path.relative_to(ROOT)): sha256(path) for path in files},
    }


def verify_candidate_snapshot(snapshot):
    return all((ROOT / relative).is_file() and sha256(ROOT / relative) == digest for relative, digest in snapshot["files"].items())


def close(left, right, tolerance=0.001):
    return left is not None and right is not None and abs(left - right) <= tolerance


def audit_b1_group(folder, concurrency):
    folder = Path(folder)
    records = load_jsonl(folder / "requests.jsonl")
    scores = {row["question_id"]: row for row in load_jsonl(folder / "scores.jsonl")}
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    slo = json.loads((folder / "acceptance.json").read_text(encoding="utf-8"))
    violations = []
    rows = []
    for record in records:
        started = record.get("start_monotonic")
        ended = record.get("end_monotonic")
        dify_started = record.get("dify_start_monotonic")
        checks = {
            "request_success": record.get("success") is True,
            "dify_sent": record.get("dify_sent") is True,
            "no_external_semantic_stage": record.get("semantic_direct") is None,
            "baseline_inputs_empty": (record.get("request_body", {}).get("inputs") or {}) == {},
            "score_uses_returned_evidence": scores[record["question_id"]]["returned_document_ids"] == [row.get("document_id") for row in record.get("ordered_segments", [])],
            "end_to_end_recomputed": close(record.get("complete_ms"), (ended - started) * 1000 if started is not None and ended is not None else None),
            "dify_elapsed_recomputed": close(record.get("dify_complete_ms"), (ended - dify_started) * 1000 if ended is not None and dify_started is not None else None),
            "ttft_from_request_start": close(record.get("first_text_ms"), (record.get("timestamps_ms") or {}).get("first_text")),
            "deadline_covers_full_request": close(record.get("deadline_monotonic") - started, 90.0) if started is not None and record.get("deadline_monotonic") is not None else False,
            "dify_inside_request": started is not None and ended is not None and dify_started is not None and started <= dify_started <= ended,
        }
        failed = [name for name, passed in checks.items() if not passed]
        violations.extend(f"{record['question_id']}:{name}" for name in failed)
        rows.append({"question_id": record["question_id"], "request_id": record["request_id"], "checks": checks, "violations": failed})
    if len(records) != 100 or len({row["question_id"] for row in records}) != 100:
        violations.append("group:question_count_or_duplicates")
    engine_requests = summary["vllm_interval"]["e2e"]["engine_requests"]
    if engine_requests != 100:
        violations.append(f"group:vllm_engine_requests_expected_100_actual_{engine_requests}")
    if not summary.get("sample_complete"):
        violations.append("group:sample_incomplete:" + ",".join(summary.get("sample_violations", [])))
    if summary.get("actual_peak_in_flight") != concurrency:
        violations.append("group:actual_peak_mismatch")
    result = {
        "captured_at": utc_now(),
        "folder": str(folder),
        "records": rows,
        "actual_vllm_engine_requests": engine_requests,
        "expected_vllm_engine_requests": 100,
        "run_finished": summary.get("run_finished"),
        "sample_complete": summary.get("sample_complete"),
        "slo_feasible": slo.get("feasible"),
        "violations": violations,
        "passed": not violations,
    }
    write_json(folder / "raw-audit.json", result)
    return result


def pair_contract(candidate_value, b1_result):
    candidate_manifest = json.loads((ROOT / candidate_value["folder"] / "run-manifest.json").read_text(encoding="utf-8"))
    b1_manifest = b1_result["manifest"]
    candidate_config = candidate_value["summary"]["configuration"]
    b1_config = b1_result["summary"]["configuration"]
    checks = {
        "question_file_sha256_identical": candidate_manifest["question_file_sha256"] == b1_manifest["question_file_sha256"],
        "question_order_identical": candidate_manifest["question_ids"] == b1_manifest["question_ids"],
        "seed_identical": candidate_manifest["question_order_seed"] == b1_manifest["question_order_seed"],
        "concurrency_identical": candidate_manifest["concurrency"] == b1_manifest["concurrency"],
        "worker_identical": candidate_config["worker"] == b1_config["worker"] == 6,
        "max_num_seqs_identical": candidate_config["max_num_seqs"] == b1_config["max_num_seqs"] == 8,
        "max_num_batched_tokens_identical": candidate_config["max_num_batched_tokens"] == b1_config["max_num_batched_tokens"] == 1024,
        "question_set_v101": candidate_manifest["question_set_version"] == b1_manifest["question_set_version"] == "1.0.1",
        "same_90s_deadline": candidate_manifest["request_timeout_seconds"] == b1_manifest["request_timeout_seconds"] == 90,
        "same_e2e_definition": candidate_manifest["request_policy"] == b1_manifest["request_policy"],
    }
    if not all(checks.values()):
        raise RuntimeError("Paired contract failed: " + json.dumps(checks))
    return checks


def run(console, output_root):
    output_root = Path(output_root)
    if (output_root / "run-state.json").exists():
        raise FileExistsError(f"Refusing to reuse {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    candidate = candidate_final()
    snapshot = candidate_snapshot()
    write_json(output_root / "candidate-source.json", snapshot)
    write_json(output_root / "historical-reference.json", historical_reference())
    state = {"mode": "paired_B1_for_frozen_r2_candidate", "status": "running", "started_at": utc_now()}
    write_json(output_root / "run-state.json", state)
    manager = None
    try:
        manager = ServiceManager(output_root)
        manager.set_worker(6)
        manager.set_vllm(8, 1024)
        baseline_app = json.loads((ROOT / "results" / "environment" / "apps.json").read_text(encoding="utf-8"))["qa:320-32"]
        pairs = {}
        for seed in (4060, 4061, 4062):
            for concurrency in (10, 20):
                key = f"candidate-seed{seed}-c{concurrency}"
                candidate_value = candidate["replay"][key]
                phase = f"paired-B1-seed{seed}-c{concurrency}"
                result = run_concurrent_group(
                    console, baseline_app, 12, 3, False, phase,
                    ROOT / "inputs" / "questions" / "questions-100.jsonl", concurrency,
                    6, 8, 1024, output_root / "replay", seed=seed,
                    quality_baseline=None, trial_log_root=output_root,
                )
                contract = pair_contract(candidate_value, result)
                raw_audit = audit_b1_group(result["folder"], concurrency)
                pairs[key] = {
                    "candidate": candidate_value,
                    "B1": {
                        "summary": result["summary"], "slo": result["slo"],
                        "raw_audit_passed": raw_audit["passed"],
                        "folder": str(result["folder"].relative_to(ROOT)),
                    },
                    "contract": contract,
                }
                write_json(output_root / "paired-progress.json", {"pairs": pairs, "updated_at": utc_now()})
                if not raw_audit["passed"]:
                    raise RuntimeError(f"B1 raw audit failed for {phase}: {raw_audit['violations']}")
        candidate_min = min(value["candidate"]["slo"]["slo_successful_rps"] for value in pairs.values() if value["candidate"]["slo"]["feasible"])
        b1_min = min(value["B1"]["slo"]["slo_successful_rps"] for value in pairs.values() if value["B1"]["slo"]["feasible"])
        quality_no_worse = all(
            value["candidate"]["summary"]["by_type"][kind][metric] + 1e-9 >= value["B1"]["summary"]["by_type"][kind][metric]
            for value in pairs.values() for kind in ("precise", "fuzzy", "similar")
            for metric in ("evidence_coverage", "answer_accuracy")
        )
        recommendation = "adopt_candidate" if quality_no_worse and candidate_min >= b1_min else "retain_B1"
        result = {
            "captured_at": utc_now(),
            "comparison_batch": "Frozen official candidate r2 paired with newly measured B1 using identical question order and service/timing contract",
            "candidate_official_root": str(CANDIDATE_ROOT.relative_to(ROOT)),
            "old_B1_role": "historical_reference_only_not_used_in_this_comparison",
            "service_config": SERVICE_CONFIG,
            "pairs": pairs,
            "selection": {
                "rule": "Adopt candidate only when all per-type evidence coverage and answer accuracy are no worse than B1 and the minimum feasible SLO successful RPS is at least B1; otherwise retain B1",
                "candidate_min_slo_rps": candidate_min,
                "B1_min_slo_rps": b1_min,
                "candidate_quality_no_worse_all_pairs_and_types": quality_no_worse,
                "recommendation": recommendation,
            },
            "candidate_source_unchanged": verify_candidate_snapshot(snapshot),
        }
        write_json(output_root / "paired-summary.json", result)
        state["status"] = "completed"
        return result
    except Exception as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if manager is not None:
            try:
                state["service_restore"] = manager.restore()
            except Exception as error:
                state["status"] = "failed"
                state["service_restore_error"] = f"{type(error).__name__}: {error}"
        state["ended_at"] = utc_now()
        write_json(output_root / "run-state.json", state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--restore-only", action="store_true")
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--email")
    parser.add_argument("--password-stdin", action="store_true")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    if args.restore_only:
        print(json.dumps(ServiceManager.restore_from_snapshot(output_root), ensure_ascii=False, indent=2))
        return
    if not args.email:
        parser.error("--email is required unless --restore-only is used")
    wait_for_console(args.host, output_root)
    password = sys.stdin.readline().rstrip("\r\n") if args.password_stdin else getpass.getpass("Dify password: ")
    console = V101Console(args.host, args.email, password, results_root=output_root)
    result = run(console, output_root)
    print(json.dumps({"output_root": str(output_root), "selection": result["selection"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
