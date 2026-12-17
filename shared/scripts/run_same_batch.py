import argparse
import getpass
import json
import os
import subprocess
import sys
from pathlib import Path

from dify_lab import utc_now, write_json
from online_experiment import DATASET_ID, ROOT, OnlineRuntime, code_hashes, enrich, run_smoke, wait_for_console
from online_audit import audit_candidate_group
from paired_b1 import audit_b1_group
from service_run import ServiceManager, run_concurrent_group
from v101_control import V101Console


def run(args):
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state_path = output / 'run-state.json'
    state = {'started_at': utc_now(), 'status': 'starting', 'groups': {}, 'code_sha256': code_hashes()}
    write_json(state_path, state)
    runtime = OnlineRuntime(output)
    manager = None
    try:
        wait_for_console(args.host, output)
        password = sys.stdin.readline().rstrip('\r\n') if args.password_stdin else getpass.getpass('Dify password: ')
        console = V101Console(args.host, args.email, password, results_root=output)
        manager = ServiceManager(output)
        manager.set_worker(6)
        manager.set_vllm(8, 1024)
        ip = subprocess.check_output(["docker", "inspect", "-f", "{{.NetworkSettings.Networks.dify_default.IPAddress}}", "enterprise-rag-qwen"], text=True).strip()
        if not ip:
            raise RuntimeError("vLLM container has no Dify network IP")
        os.environ["RAG_VLLM_URL"] = f"http://{ip}:8000"
        state["vllm_endpoint"] = os.environ["RAG_VLLM_URL"]
        base = ROOT / 'results' / 'environment'
        baseline = json.loads((base / 'apps.json').read_text(encoding='utf-8'))['qa:320-32']
        app = json.loads((base / 'semantic-app.json').read_text(encoding='utf-8'))
        candidate = {'app_id': app['app_id'], 'dataset_id': DATASET_ID, 'chunks': '320-32', 'kind': 'semantic_context'}
        runtime.start()
        run_smoke(console, runtime, candidate, output)
        state['status'] = 'running'
        write_json(state_path, state)

        for seed_offset, seed in enumerate((4060, 4061, 4062)):
            for concurrency in (10, 20):
                variants = ('B1', 'candidate')
                if (seed_offset + (concurrency == 20)) % 2:
                    variants = variants[::-1]
                manifest = None
                for variant in variants:
                    enhanced = variant == 'candidate'
                    phase = f'{variant}-seed{seed}-c{concurrency}'
                    print(f'{utc_now()} starting {phase}', flush=True)
                    kwargs = {'request_preparer': runtime.prepare_request, 'enrich_record': enrich} if enhanced else {}
                    result = run_concurrent_group(
                        console, candidate if enhanced else baseline, 12, 8 if enhanced else 3, enhanced,
                        phase, ROOT / 'inputs' / 'questions' / 'questions-100.jsonl', concurrency, 6, 8, 1024,
                        output / 'replay', seed=seed, quality_baseline=None, trial_log_root=output, **kwargs,
                    )
                    keys = ('question_file_sha256', 'question_ids', 'question_order_seed', 'concurrency',
                            'question_set_version', 'request_timeout_seconds', 'request_policy')
                    contract = {key: result['manifest'][key] for key in keys}
                    if manifest is not None and manifest != contract:
                        raise RuntimeError(f'Unmatched workload for {phase}')
                    manifest = contract
                    if enhanced:
                        audit = audit_candidate_group(result['folder'], expected_questions=100,
                                                      expected_engine_requests=200, require_concurrency=concurrency)
                    else:
                        audit = audit_b1_group(result['folder'], concurrency)
                    state['groups'][phase] = {
                        'raw_audit_passed': audit['passed'], 'slo': result['slo'],
                        'folder': str(result['folder'].relative_to(output)),
                    }
                    write_json(state_path, state)
                    print(f'{utc_now()} finished {phase} audit={audit["passed"]}', flush=True)
                    if not audit['passed']:
                        raise RuntimeError(f'Raw audit failed for {phase}: {audit["violations"]}')
        state['status'] = 'completed'
    except BaseException as error:
        state['status'] = 'failed'
        state['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        try:
            if runtime.gateway_url is not None or manager is not None:
                runtime.stop()
        finally:
            try:
                if manager is not None:
                    state['service_restore'] = manager.restore()
                    if not state['service_restore']['passed']:
                        state['status'] = 'failed'
                        raise RuntimeError('Service restore did not pass')
            except BaseException as error:
                state['status'] = 'failed'
                state['restore_error'] = f'{type(error).__name__}: {error}'
                raise
            finally:
                state['ended_at'] = utc_now()
                write_json(state_path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--host', default='http://127.0.0.1:8080')
    parser.add_argument('--email', required=True)
    parser.add_argument('--password-stdin', action='store_true')
    run(parser.parse_args())
