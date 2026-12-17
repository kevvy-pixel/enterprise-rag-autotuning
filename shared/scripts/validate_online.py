import argparse
import json
import subprocess
from pathlib import Path

from dify_lab import write_json
from log_utils import sha256
from online_audit import audit_candidate_group, audit_semantic_failure_group
from online_experiment import code_hashes

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    state = json.loads((output_root / "run-state.json").read_text(encoding="utf-8"))
    smoke = json.loads((output_root / "smoke-validation.json").read_text(encoding="utf-8"))
    normal_folder = Path(smoke["normal"]["folder"])
    normal = audit_candidate_group(
        normal_folder, expected_questions=3, expected_engine_requests=6,
        require_concurrency=2, gateway_health=smoke["normal"].get("gateway_health"),
    )
    failure = audit_semantic_failure_group(Path(smoke["semantic_failure"]["folder"]), expected_engine_requests=1)
    smoke_code_current = smoke.get("code_sha256") == code_hashes()
    expected = {f"candidate-seed{seed}-c{concurrency}" for seed in (4060, 4061, 4062) for concurrency in (10, 20)}
    final_path = output_root / "final-summary.json"
    final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.is_file() else {"replay": {}}
    replay = final["replay"]
    formal_required = state["mode"] in {"all", "formal"}
    groups = {}
    for key, value in replay.items():
        seed = key.split("seed", 1)[1].split("-c", 1)[0]
        concurrency = int(key.rsplit("-c", 1)[1])
        folder = ROOT / value["folder"]
        audit = audit_candidate_group(folder, 100, 200, concurrency)
        groups[key] = {
            "folder": str(folder),
            "raw_audit_passed": audit["passed"],
            "run_finished": value["summary"]["run_finished"],
            "sample_complete": value["summary"]["sample_complete"],
            "slo_feasible": value["slo"]["feasible"],
            "succeeded": value["summary"]["succeeded"],
            "failed": value["summary"]["failed"],
            "timeouts": value["summary"]["timeouts"],
            "unsent": value["summary"]["unsent"],
            "actual_peak_in_flight": value["summary"]["actual_peak_in_flight"],
            "vllm_engine_requests": audit["actual_vllm_engine_requests"],
            "seed": int(seed),
            "violations": audit["violations"],
        }
    historical = json.loads((output_root / "historical-reference.json").read_text(encoding="utf-8"))
    historical_checks = {}
    for name, item in historical["files"].items():
        if not item.get("available", True):
            historical_checks[name] = None
            continue
        path = Path(item["path"])
        historical_checks[name] = path.is_file() and sha256(path) == item["sha256"]
    restore_path = output_root / "environment" / "service-restored.json"
    restore = json.loads(restore_path.read_text(encoding="utf-8")) if restore_path.is_file() else {"passed": False}
    token_count = None
    token_error = None
    try:
        token_count = int(subprocess.check_output([
            "docker", "exec", "dify-db_postgres-1", "sh", "-c",
            'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At -c "SELECT count(*) FROM api_tokens;"',
        ], text=True).strip())
    except Exception as error:
        token_error = f"{type(error).__name__}: {error}"
    gateway = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", "enterprise-semantic-gateway"], text=True, capture_output=True)
    gateway_present = gateway.returncode == 0
    group_set_ok = set(replay) == expected if formal_required else not replay
    raw_groups_ok = all(row["raw_audit_passed"] for row in groups.values())
    slo_groups_ok = all(row["slo_feasible"] for row in groups.values())
    checks = {
        "run_completed": state.get("status") == "completed",
        "smoke_passed": smoke.get("passed") is True,
        "smoke_code_current": smoke_code_current,
        "normal_raw_audit_replayed": normal["passed"],
        "semantic_failure_raw_audit_replayed": failure["passed"],
        "formal_group_set_complete": group_set_ok,
        "formal_raw_audits_passed": raw_groups_ok,
        "formal_slo_passed": slo_groups_ok,
        "historical_files_preserved": all(value is not False for value in historical_checks.values()),
        "services_restored": restore.get("passed") is True,
        "temporary_gateway_removed": not gateway_present,
        "temporary_api_tokens_removed": token_count == 0,
    }
    result = {
        "output_root": str(output_root),
        "mode": state["mode"],
        "checks": checks,
        "smoke": {
            "normal_raw_audit_passed": normal["passed"],
            "normal_vllm_engine_requests": normal["actual_vllm_engine_requests"],
            "semantic_peak_overlap": normal["semantic_peak_overlap"],
            "gateway_peak": normal.get("gateway_health", {}).get("peak"),
            "failure_raw_audit_passed": failure["passed"],
            "deadline_and_cancellation": smoke["deadline_and_cancellation"],
        },
        "groups": groups,
        "historical_files_preserved": historical_checks,
        "service_restore": restore,
        "temporary_api_tokens_remaining": token_count,
        "temporary_api_token_error": token_error,
        "temporary_gateway_present": gateway_present,
        "passed": all(checks.values()),
    }
    write_json(output_root / "delivery-validation.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
