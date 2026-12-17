import json
import os
import subprocess
import time
from pathlib import Path

import requests

from dify_lab import utc_now, write_json
from online_semantic import SemanticClient

ROOT = (Path(__file__).resolve().parents[2] / "shared")

class OnlineRuntime:
    def __init__(self, output_root):
        self.output_root = Path(output_root)
        self.gateway_url = None
        self.client = None

    def start(self):
        subprocess.run(["docker", "rm", "-f", "enterprise-semantic-gateway"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        environment = json.loads(subprocess.check_output([
            "docker", "inspect", "-f", "{{json .Config.Env}}", "dify-worker-1"
        ], text=True))
        create_args = [
            "docker", "create", "--name", "enterprise-semantic-gateway", "--network", "dify_default", "--volumes-from", "dify-api-1:ro",
            "-e", "PYTHONPATH=/app/api", "-w", "/app/api", "--entrypoint", "/app/api/.venv/bin/python",
        ]
        for item in environment:
            create_args.extend(["-e", item])
        create_args.extend(["langgenius/dify-api:1.20.0", "/tmp/semantic_gateway.py"])
        subprocess.run(create_args, check=True)
        subprocess.run(["docker", "cp", str(ROOT / "scripts" / "semantic_gateway.py"), "enterprise-semantic-gateway:/tmp/semantic_gateway.py"], check=True)
        subprocess.run(["docker", "start", "enterprise-semantic-gateway"], check=True)
        ip = subprocess.check_output([
            "docker", "inspect", "-f", "{{.NetworkSettings.Networks.dify_default.IPAddress}}", "enterprise-semantic-gateway"
        ], text=True).strip()
        rerank_ip = subprocess.check_output([
            "docker", "inspect", "-f", "{{.NetworkSettings.Networks.dify_default.IPAddress}}", "enterprise-rag-rerank"
        ], text=True).strip()
        self.gateway_url = f"http://{ip}:9001"
        self.client = SemanticClient(self.gateway_url, f"http://{rerank_ip}:8002/v1/rerank", vllm_url=os.environ.get("RAG_VLLM_URL", "http://127.0.0.1:8000"))
        deadline = time.time() + 60
        last_error = None
        while time.time() < deadline:
            try:
                response = requests.get(self.gateway_url + "/health", timeout=3)
                if response.status_code == 200:
                    write_json(self.output_root / "environment" / "gateway-lifecycle.json", {
                        "gateway_url": self.gateway_url,
                        "health": response.json(),
                        "started_at": utc_now(),
                    })
                    return
                last_error = f"HTTP {response.status_code}: {response.text[:500]}"
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
            time.sleep(1)
        raise RuntimeError(f"GATEWAY_START_FAILED: {self.gateway_url}; last_error={last_error}")

    def health(self):
        response = requests.get(self.gateway_url + "/health", timeout=5)
        response.raise_for_status()
        return response.json()

    def prepare_request(self, question, deadline, stop_event):
        context, trace = self.client.prepare(question, deadline=deadline, stop_event=stop_event)
        inputs = {"retrieved_context": context} if trace.get("success") else {}
        return inputs, trace

    def stop(self):
        subprocess.run(["docker", "rm", "-f", "enterprise-semantic-gateway"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lifecycle = self.output_root / "environment" / "gateway-lifecycle.json"
        if lifecycle.is_file():
            value = json.loads(lifecycle.read_text(encoding="utf-8"))
            if "stopped_at" not in value:
                value["stopped_at"] = utc_now()
                write_json(lifecycle, value)
