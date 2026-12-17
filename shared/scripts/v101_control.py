import argparse
import copy
import getpass
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import requests

from dify_lab import DifyConsole, load_jsonl, stream_chat, utc_now, write_json

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "inputs" / "pilot"
PROVIDER = "langgenius/openai_api_compatible/openai_api_compatible"
RERANKER_NAME = "ms-marco-MiniLM-L6-v2"
RERANKER_ENDPOINT = "http://enterprise-rag-rerank:8002/v1/rerank"
RERANKER_WEIGHTS = Path("__RERANKER_WEIGHTS_DIR__")
DATASET_NAMES = {
    "320-32": "EnterpriseRAG v101 20261209 BGE 320-32",
    "512-64": "EnterpriseRAG v101 20261209 BGE 512-64",
}
APP_NAMES = {
    ("retrieval", "320-32"): "EnterpriseRAG v101 20261209 retrieval c320",
    ("retrieval", "512-64"): "EnterpriseRAG v101 20261209 retrieval c512",
    ("qa", "320-32"): "EnterpriseRAG v101 20261209 qa c320",
    ("qa", "512-64"): "EnterpriseRAG v101 20261209 qa c512",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_inputs(output_root=None):
    question_dir = ROOT / "inputs" / "questions"
    manifest = json.loads((question_dir / "manifest.json").read_text(encoding="utf-8"))
    questions = load_jsonl(question_dir / "questions-100.jsonl")
    files = {
        name: {"expected": expected, "actual": sha256(question_dir / name)}
        for name, expected in manifest["files_sha256"].items()
    }
    documents = json.loads((PILOT / "sample" / "manifest.json").read_text(encoding="utf-8"))["documents"]
    document_checks = []
    for document in documents:
        actual = sha256(PILOT / "sample" / "documents" / f"{document['id']}.txt")
        document_checks.append({
            "document_id": document["id"],
            "actual": actual,
            "sample_match": actual == document["sha256"],
            "question_match": document["id"] not in manifest["source_document_sha256"] or actual == manifest["source_document_sha256"][document["id"]],
        })
    evidence_checks = []
    for row in questions:
        for evidence in row["gold_evidence"]:
            lines = (PILOT / "sample" / "documents" / f"{evidence['document_id']}.txt").read_text(encoding="utf-8").splitlines()
            source_line = lines[evidence["line"] - 1] if 0 < evidence["line"] <= len(lines) else ""
            evidence_checks.append({
                "question_id": row["question_id"],
                "quote_in_line": evidence["quote"] in source_line,
                "document_in_gold_ids": evidence["document_id"] in row["gold_document_ids"],
            })
    result = {
        "version": manifest["version"],
        "archive_sha256": sha256(ROOT / "inputs" / "archives" / "EnterpriseRAG-English-questions-v1.0.1.zip"),
        "manifest": manifest,
        "file_hashes": files,
        "counts": {
            "questions": len(questions),
            "unique_ids": len({row["question_id"] for row in questions}),
            "dev": sum(row["split"] == "dev" for row in questions),
            "test": sum(row["split"] == "test" for row in questions),
            "precise": sum(row["question_type"] == "precise" for row in questions),
            "fuzzy": sum(row["question_type"] == "fuzzy" for row in questions),
            "similar": sum(row["question_type"] == "similar" for row in questions),
        },
        "document_checks": document_checks,
        "evidence_checks": evidence_checks,
    }
    result["all_checks_pass"] = (
        all(row["actual"] == row["expected"] for row in files.values())
        and all(row["sample_match"] and row["question_match"] for row in document_checks)
        and all(row["quote_in_line"] and row["document_in_gold_ids"] for row in evidence_checks)
        and result["counts"] == {"questions": 100, "unique_ids": 100, "dev": 80, "test": 20, "precise": 45, "fuzzy": 45, "similar": 10}
    )
    output_root = Path(output_root) if output_root else ROOT / "results"
    write_json(output_root / "environment" / "input-audit.json", result)
    if not result["all_checks_pass"]:
        raise RuntimeError("v1.0.1 input audit failed")
    return result


def audit_reranker(output_root=None):
    output_root = Path(output_root) if output_root else ROOT / "results"
    output = output_root / "environment" / "reranker"
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((RERANKER_WEIGHTS / "config.json").read_text(encoding="utf-8"))
    source = json.loads((RERANKER_WEIGHTS / "source.json").read_text(encoding="utf-8"))
    weights_record = next(row for row in source.get("Data", {}).get("Files", []) if row.get("Name") == "model.safetensors")
    shutil.copyfile(RERANKER_WEIGHTS / "config.json", output / "config.json")
    shutil.copyfile(RERANKER_WEIGHTS / "source.json", output / "source.json")
    result = {
        "requested_name": RERANKER_NAME,
        "endpoint": RERANKER_ENDPOINT,
        "device": "CPU",
        "framework": "PyTorch AutoModelForSequenceClassification",
        "weights_path": str(RERANKER_WEIGHTS),
        "weights_sha256": sha256(RERANKER_WEIGHTS / "model.safetensors"),
        "config_sha256": sha256(RERANKER_WEIGHTS / "config.json"),
        "config_name_or_path": config.get("_name_or_path"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "max_position_embeddings": config.get("max_position_embeddings"),
        "model_scope_revision": weights_record.get("Revision"),
        "model_scope_recorded_sha256": weights_record.get("Sha256"),
        "service_script": "/tmp/rerank_cpu.py inside enterprise-rag-rerank; source work/rag-lab/rerank_cpu.py",
        "candidate_pool_for_rerank_experiments": 12,
        "score_threshold_enabled": False,
        "note": "The local config names L-12-v2 while num_hidden_layers is 6. The actual weights and config hashes, rather than the alias alone, identify the artifact.",
    }
    write_json(output / "runtime.json", result)
    return result


class V101Console(DifyConsole):
    def __init__(self, *args, results_root=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.results_root = Path(results_root) if results_root else ROOT / "results"

    def ensure_reranker(self):
        catalog = self.call("GET", self.base + "/workspaces/current/models/model-types/rerank")
        exists = any(model.get("model") == RERANKER_NAME for provider in catalog["data"] for model in provider.get("models", []))
        if not exists:
            result = self.call("POST", self.base + f"/workspaces/current/model-providers/{PROVIDER}/models/credentials", json={
                "model": RERANKER_NAME,
                "model_type": "rerank",
                "name": "EnterpriseRAG CPU MiniLM v101",
                "credentials": {
                    "display_name": RERANKER_NAME,
                    "api_key": "local-rag-lab",
                    "endpoint_url": "http://enterprise-rag-rerank:8002",
                    "rerank_endpoint_url": RERANKER_ENDPOINT,
                    "endpoint_model_name": RERANKER_NAME,
                    "context_size": "512",
                    "vision_support": "no_support",
                },
            })
            write_json(ROOT / "results" / "environment" / "reranker" / "registration.json", result)
        catalog = self.call("GET", self.base + "/workspaces/current/models/model-types/rerank")
        write_json(ROOT / "results" / "environment" / "reranker" / "catalog.json", catalog)
        return catalog

    def ensure_dataset(self, chunks):
        max_tokens, overlap = (320, 32) if chunks == "320-32" else (512, 64)
        name = DATASET_NAMES[chunks]
        dataset = self.dataset_by_name(name)
        created = dataset is None
        if dataset is None:
            dataset = self.call("POST", self.base + "/datasets", json={
                "name": name,
                "description": "Independent v1.0.1 retrieval experiments; original baseline is not modified.",
                "indexing_technique": None,
            })
        dataset_id = dataset["id"]
        docs_url = f"{self.base}/datasets/{dataset_id}/documents"
        docs = self.call("GET", docs_url, params={"limit": 100})["data"]
        present = {row["name"] for row in docs}
        files = sorted((PILOT / "sample" / "documents").glob("*.txt"))
        missing = [path for path in files if path.name not in present]
        if missing:
            key_record = self.call("POST", self.base + "/datasets/api-keys", json={"dataset_ids": [dataset_id]})
            knowledge = requests.Session()
            knowledge.trust_env = False
            knowledge.headers["Authorization"] = "Bearer " + key_record["token"]
            try:
                for path in missing:
                    response = knowledge.post(self.host + f"/v1/datasets/{dataset_id}/document/create-by-text", json={
                        "name": path.name,
                        "text": path.read_text(encoding="utf-8"),
                        "indexing_technique": "high_quality",
                        "embedding_model": "bge-small-en-v1.5",
                        "embedding_model_provider": PROVIDER,
                        "process_rule": {"mode": "custom", "rules": {
                            "pre_processing_rules": [],
                            "segmentation": {"separator": "\n\n", "max_tokens": max_tokens, "chunk_overlap": overlap},
                        }},
                    }, timeout=90)
                    if not response.ok:
                        raise RuntimeError(f"Create document {path.name}: HTTP {response.status_code}; {response.text[:500]}")
            finally:
                self.call("DELETE", self.base + "/datasets/api-keys/" + key_record["id"])
        expected_names = {path.name for path in files}
        retried = set()
        for _ in range(240):
            docs = self.call("GET", docs_url, params={"limit": 100})["data"]
            imported = [row for row in docs if row["name"] in expected_names]
            complete = sum(row.get("indexing_status") == "completed" for row in imported)
            errors = {row["id"] for row in imported if row.get("indexing_status") == "error"}
            retry = errors - retried
            if retry:
                self.call("POST", self.base + f"/datasets/{dataset_id}/retry", json={"document_ids": sorted(retry)})
                retried.update(retry)
            if complete == len(files):
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"Indexing did not finish for {name}: {complete}/{len(files)}")
        write_json(ROOT / "results" / "environment" / f"dataset-{chunks}.json", {
            "id": dataset_id,
            "name": name,
            "created": created,
            "documents_created": [path.name for path in missing],
            "documents": docs,
            "process_rule": {"separator": "\n\n", "max_tokens": max_tokens, "chunk_overlap": overlap},
        })
        return dataset_id

    def set_candidate_pool(self, dataset_id, candidate_pool, rerank=False, search_method=None, score_threshold=None):
        current = self.call("GET", f"{self.base}/datasets/{dataset_id}")
        before = current.get("retrieval_model_dict") or current.get("retrieval_model")
        retrieval = copy.deepcopy(before or {})
        retrieval.update({
            "top_k": candidate_pool,
            "search_method": search_method or "semantic_search",
            "reranking_enable": rerank,
            "reranking_mode": "reranking_model" if rerank else None,
            "reranking_model": {
                "reranking_provider_name": PROVIDER,
                "reranking_model_name": RERANKER_NAME,
            } if rerank else {"reranking_provider_name": "", "reranking_model_name": ""},
            "score_threshold_enabled": score_threshold is not None,
            "score_threshold": score_threshold,
        })
        updated = self.call("PATCH", f"{self.base}/datasets/{dataset_id}", json={"retrieval_model": retrieval})
        after = updated.get("retrieval_model_dict") or updated.get("retrieval_model")
        result = {
            "dataset_id": dataset_id,
            "candidate_pool": candidate_pool,
            "retrieval_model_before": before,
            "retrieval_model_after": after,
            "updated_at": utc_now(),
        }
        write_json(self.results_root / "configs" / f"dataset-{dataset_id}-pool{candidate_pool}.json", result)
        if (after or {}).get("top_k") != candidate_pool:
            raise RuntimeError(f"Dataset candidate pool did not take effect: {after}")
        return result

    def base_graph(self, kind):
        config = json.loads((ROOT / "inputs" / "baseline-config.json").read_text(encoding="utf-8"))
        active = next(row for row in reversed(config["workflows"]) if row["version"] != "draft")
        graph = copy.deepcopy(active["graph"])
        features = copy.deepcopy(active["features"])
        if kind == "retrieval":
            nodes = graph["nodes"]
            llm_ids = {node["id"] for node in nodes if node.get("data", {}).get("type") == "llm"}
            retrieval_id = next(node["id"] for node in nodes if node.get("data", {}).get("type") == "knowledge-retrieval")
            answer_id = next(node["id"] for node in nodes if node.get("data", {}).get("type") == "answer")
            replacement_edge = None
            for edge in graph["edges"]:
                if edge.get("source") in llm_ids and edge.get("target") == answer_id:
                    replacement_edge = copy.deepcopy(edge)
                    break
            graph["nodes"] = [node for node in nodes if node["id"] not in llm_ids]
            graph["edges"] = [edge for edge in graph["edges"] if edge.get("source") not in llm_ids and edge.get("target") not in llm_ids]
            if replacement_edge is None:
                replacement_edge = {"id": f"{retrieval_id}-{answer_id}", "source": retrieval_id, "target": answer_id, "sourceHandle": "source", "targetHandle": "target", "type": "custom", "data": {"sourceType": "knowledge-retrieval", "targetType": "answer", "isInIteration": False}}
            replacement_edge["id"] = f"{retrieval_id}-{answer_id}"
            replacement_edge["source"] = retrieval_id
            replacement_edge["target"] = answer_id
            replacement_edge["data"]["sourceType"] = "knowledge-retrieval"
            replacement_edge["data"]["targetType"] = "answer"
            graph["edges"].append(replacement_edge)
            for node in graph["nodes"]:
                if node["id"] == answer_id:
                    node["data"]["answer"] = "Retrieval complete."
        return graph, features

    def ensure_apps(self, dataset_ids):
        result = {}
        for (kind, chunks), name in APP_NAMES.items():
            app = self.app_by_name(name)
            created = app is None
            if app is None:
                app = self.call("POST", self.base + "/apps", json={
                    "name": name,
                    "mode": "advanced-chat",
                    "description": "Independent v1.0.1 retrieval experiment; baseline is not modified.",
                })
            result[f"{kind}:{chunks}"] = {"app_id": app["id"], "name": name, "kind": kind, "chunks": chunks, "dataset_id": dataset_ids[chunks], "created": created}
        write_json(ROOT / "results" / "environment" / "apps.json", result)
        return result

    def configure_app(self, app_info, candidate_pool, top_k, rerank, config_id, search_method=None, score_threshold=None):
        dataset_result = self.set_candidate_pool(app_info["dataset_id"], candidate_pool, rerank, search_method, score_threshold)
        try:
            current = self.call("GET", f"{self.base}/apps/{app_info['app_id']}/workflows/draft")
            graph = copy.deepcopy(current["graph"])
            features = copy.deepcopy(current["features"])
        except RuntimeError as error:
            if "draft_workflow_not_exist" not in str(error):
                raise
            graph, features = self.base_graph(app_info["kind"])
        retrieval_nodes = [node for node in graph["nodes"] if node.get("data", {}).get("type") == "knowledge-retrieval"]
        if len(retrieval_nodes) != 1:
            raise RuntimeError("Expected one knowledge retrieval node")
        retrieval = retrieval_nodes[0]["data"]
        retrieval.update(
            dataset_ids=[app_info["dataset_id"]],
            retrieval_mode="multiple",
            single_retrieval_config=None,
            multiple_retrieval_config={
                "top_k": top_k,
                "score_threshold": score_threshold,
                "reranking_mode": "reranking_model",
                "reranking_enable": rerank,
                "reranking_model": {"provider": PROVIDER, "model": RERANKER_NAME} if rerank else None,
                "weights": None,
            },
            metadata_filtering_mode="disabled",
        )
        if app_info["kind"] == "qa":
            llm_nodes = [node for node in graph["nodes"] if node.get("data", {}).get("type") == "llm"]
            if len(llm_nodes) != 1:
                raise RuntimeError("Expected one LLM node")
            llm = llm_nodes[0]["data"]
            llm["model"] = {"name": "qwen3-1.7B", "provider": PROVIDER, "mode": "chat", "completion_params": {"temperature": 0.0, "max_tokens": 256}}
            llm["context"] = {"enabled": True, "variable_selector": [retrieval_nodes[0]["id"], "result"]}
            llm["prompt_template"] = [
                {"role": "system", "text": "Answer using only the retrieved enterprise documents. Include the relevant evidence. When there is insufficient evidence, say that the information was not found.\n{{#context#}}"},
                {"role": "user", "text": "{{#sys.query#}}"},
            ]
        features["retriever_resource"] = {"enabled": True}
        draft = {"graph": graph, "features": features}
        version_hash = current.get("hash") or current.get("unique_hash") if "current" in locals() else None
        if version_hash:
            draft["hash"] = version_hash
        saved = self.call("POST", f"{self.base}/apps/{app_info['app_id']}/workflows/draft", json=draft)
        published = self.call("POST", f"{self.base}/apps/{app_info['app_id']}/workflows/publish", json={
            "marked_name": config_id[-20:],
            "marked_comment": "v1.0.1; two-level Top-K; explicit retrieval method and threshold; fixed Qwen for QA.",
        })
        export = {
            "config_id": config_id,
            "app": app_info,
            "dataset_candidate_pool": candidate_pool,
            "search_method": search_method or "semantic_search",
            "node_top_k": top_k,
            "reranker_enabled": rerank,
            "reranker": {"name": RERANKER_NAME, "endpoint": RERANKER_ENDPOINT, "device": "CPU", "candidate_pool": candidate_pool} if rerank else None,
            "score_threshold_enabled": score_threshold is not None,
            "score_threshold": score_threshold,
            "dataset_update": dataset_result,
            "graph": graph,
            "features": features,
            "draft_response": {key: saved.get(key) for key in ("hash", "unique_hash", "updated_at") if key in saved},
            "publish_response": {key: published.get(key) for key in ("id", "version", "marked_name", "created_at") if key in published},
            "captured_at": utc_now(),
        }
        write_json(self.results_root / "configs" / f"{config_id}.json", export)
        return export


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["provision", "smoke"])
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--email", required=True)
    parser.add_argument("--password-stdin", action="store_true")
    args = parser.parse_args()
    password = sys.stdin.readline().rstrip("\r\n") if args.password_stdin else getpass.getpass("Dify password: ")
    audit_inputs()
    reranker = audit_reranker()
    console = V101Console(args.host, args.email, password)
    if args.command == "provision":
        console.ensure_reranker()
        dataset_ids = {chunks: console.ensure_dataset(chunks) for chunks in DATASET_NAMES}
        apps = console.ensure_apps(dataset_ids)
        for chunks in DATASET_NAMES:
            console.configure_app(apps[f"retrieval:{chunks}"], 4, 3, False, f"c{chunks.split('-')[0]}-pool4-k3-r0")
            console.configure_app(apps[f"qa:{chunks}"], 4, 3, False, f"qa-c{chunks.split('-')[0]}-pool4-k3-r0")
        print(json.dumps({"datasets": dataset_ids, "apps": apps, "reranker": reranker}, ensure_ascii=False, indent=2))
    else:
        apps = json.loads((ROOT / "results" / "environment" / "apps.json").read_text(encoding="utf-8"))
        question = next(row for row in load_jsonl(ROOT / "inputs" / "questions" / "questions-dev.jsonl") if row["question_id"] == "Q005")
        output = ROOT / "results" / "smoke"
        output.mkdir(parents=True, exist_ok=True)
        scenarios = [
            ("retrieval:320-32", 4, 3, False, "smoke-c320-pool4-k3-r0"),
            ("retrieval:320-32", 12, 5, False, "smoke-c320-pool12-k5-r0"),
            ("retrieval:320-32", 12, 5, True, "smoke-c320-pool12-k5-r1"),
            ("qa:512-64", 4, 3, False, "smoke-qa-c512-pool4-k3-r0"),
        ]
        for key, pool, top_k, rerank, config_id in scenarios:
            console.configure_app(apps[key], pool, top_k, rerank, config_id)
            with console.temporary_app_key(apps[key]["app_id"]) as token:
                record = stream_chat(console.host, token, question, config_id, "smoke", event_callback=None)
            write_json(output / f"{config_id}.json", record)
            print(config_id, "success", record["success"], "segments", len(record["ordered_segments"]), "answer", record["answer"][:120], flush=True)


if __name__ == "__main__":
    main()
