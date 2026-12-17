import argparse
import json
import subprocess
from pathlib import Path

from dify_lab import write_json
from log_utils import sha256
from paired_b1 import EXPECTED_KEYS, audit_b1_group, verify_candidate_snapshot

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    final = json.loads((output_root / "paired-summary.json").read_text(encoding="utf-8"))
    state = json.loads((output_root / "run-state.json").read_text(encoding="utf-8"))
    snapshot = json.loads((output_root / "candidate-source.json").read_text(encoding="utf-8"))
    groups = {}
    for key, pair in final["pairs"].items():
        concurrency = int(key.rsplit("-c", 1)[1])
        audit = audit_b1_group(ROOT / pair["B1"]["folder"], concurrency)
        groups[key] = {
            "B1_raw_audit_passed": audit["passed"],
            "B1_slo_feasible": pair["B1"]["slo"]["feasible"],
            "candidate_raw_audit_passed": pair["candidate"]["raw_audit_passed"],
            "candidate_slo_feasible": pair["candidate"]["slo"]["feasible"],
            "contract_passed": all(pair["contract"].values()),
            "B1_vllm_engine_requests": audit["actual_vllm_engine_requests"],
            "candidate_vllm_engine_requests": pair["candidate"]["summary"]["vllm_interval"]["e2e"]["engine_requests"],
            "violations": audit["violations"],
        }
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
    historical = json.loads((output_root / "historical-reference.json").read_text(encoding="utf-8"))
    historical_checks = {}
    for name, item in historical["files"].items():
        if not item.get("available", True):
            historical_checks[name] = None
            continue
        path = Path(item["path"])
        historical_checks[name] = path.is_file() and sha256(path) == item["sha256"]
    candidate_unchanged = verify_candidate_snapshot(snapshot)
    checks = {
        "run_completed": state.get("status") == "completed",
        "paired_group_set_complete": set(final["pairs"]) == EXPECTED_KEYS,
        "B1_raw_audits_passed": all(row["B1_raw_audit_passed"] for row in groups.values()),
        "candidate_raw_audits_passed": all(row["candidate_raw_audit_passed"] for row in groups.values()),
        "pair_contracts_passed": all(row["contract_passed"] for row in groups.values()),
        "candidate_source_unchanged": candidate_unchanged and final.get("candidate_source_unchanged") is True,
        "historical_files_preserved": all(value is not False for value in historical_checks.values()),
        "services_restored": restore.get("passed") is True,
        "temporary_gateway_removed": not gateway_present,
        "temporary_api_tokens_removed": token_count == 0,
    }
    result = {
        "output_root": str(output_root),
        "checks": checks,
        "groups": groups,
        "all_B1_slo_feasible": all(row["B1_slo_feasible"] for row in groups.values()),
        "all_candidate_slo_feasible": all(row["candidate_slo_feasible"] for row in groups.values()),
        "selection": final["selection"],
        "candidate_source_unchanged": candidate_unchanged,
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
