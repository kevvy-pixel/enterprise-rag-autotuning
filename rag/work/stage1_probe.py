"""Run the deployed native Dify retrieval path with process-local Top-K overrides."""

import json
import sys
import time
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

from sqlalchemy import event
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import set_committed_value

from app import app
from core.rag.retrieval.dataset_retrieval import DatasetRetrieval
from core.workflow.nodes.knowledge_retrieval.retrieval import KnowledgeRetrievalRequest
from extensions.ext_database import db
from models import Dataset

DATASET_ID = "__DIFY_DATASET_320_ID__"
ENGINE = DatasetRetrieval._retriever.__globals__["RetrievalService"]


def probe(question, config, initial, dataset_k, node_k):
    calls = []
    actual_retrieve = ENGINE.retrieve

    def override_dataset(session, instance):
        if isinstance(instance, Dataset) and instance.id == DATASET_ID:
            set_committed_value(instance, "retrieval_model", {**initial, "top_k": dataset_k})

    def retrieve(**kw):
        result = actual_retrieve(**kw)
        calls.append({"k": kw["top_k"], "dataset_id": kw["dataset_id"],
                      "ids": [doc.metadata["doc_id"] for doc in result]})
        return result

    event.listen(Session, "loaded_as_persistent", override_dataset)
    started = time.monotonic()
    try:
        with app.app_context(), db.session() as session, patch.object(ENGINE, "retrieve", side_effect=retrieve):
            dataset = session.get(Dataset, DATASET_ID)
            found = DatasetRetrieval().knowledge_retrieval(session=session, request=KnowledgeRetrievalRequest(
                tenant_id=dataset.tenant_id, user_id=dataset.created_by, app_id=config["app_id"], user_from="account",
                dataset_ids=[DATASET_ID], query=question["question"], retrieval_mode="multiple", top_k=node_k,
                score_threshold=0.0, reranking_enable=False, reranking_mode="reranking_model",
            ))
    finally:
        event.remove(Session, "loaded_as_persistent", override_dataset)
    return {"question_id": question["question_id"], "dataset_k": dataset_k, "node_k": node_k,
            "engine_calls": calls, "node_output_count": len(found),
            "node_output_metadata": [item.metadata.model_dump(mode="json") for item in found],
            "elapsed_ms": (time.monotonic() - started) * 1000,
            "scope": "deployed DatasetRetrieval.knowledge_retrieval from native multiple node; process-local settings"}


def run(value, output):
    with app.app_context(), db.session() as session:
        initial = dict(session.get(Dataset, DATASET_ID).retrieval_model)
    initial_expected = initial["top_k"]
    if initial_expected != 12 or initial["reranking_enable"] or initial["score_threshold_enabled"]:
        raise ValueError("Native dataset retrieval settings differ from B1 snapshot")
    for dataset_k, node_k in ((12, 3), (12, 8), (24, 3), (24, 8)):
        for question in value["questions"]:
            result = probe(question, value, initial, dataset_k, node_k)
            print(json.dumps(result, ensure_ascii=False), file=output, flush=True)
            if len(result["engine_calls"]) != 1 or not result["engine_calls"][0]["ids"] or not result["node_output_count"]:
                raise RuntimeError("Native path did not return verifiable candidates")
    with app.app_context(), db.session() as session:
        if session.get(Dataset, DATASET_ID).retrieval_model != initial:
            raise RuntimeError("Persistent dataset settings changed")


from statistics import median
from urllib.request import Request, urlopen

from models.model import ApiToken, ApiTokenType


def chat_probe(question, token):
    request = Request(
        'http://nginx/v1/chat-messages',
        data=json.dumps({'inputs': {}, 'query': question['question'], 'response_mode': 'streaming',
                         'user': 'enterprise-rag-stage1-20261214', 'conversation_id': ''}).encode(),
        headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'},
    )
    started = time.monotonic()
    result = {'question_id': question['question_id'], 'events': {}, 'nodes': [], 'ttft_ms': None}
    with urlopen(request, timeout=35) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            event = json.loads(line[5:])
            name = event.get('event')
            elapsed = round((time.monotonic() - started) * 1000, 2)
            result['events'][name] = result['events'].get(name, 0) + 1
            result['conversation_id'] = event.get('conversation_id') or result.get('conversation_id')
            data = event.get('data') or {}
            if name == 'node_finished':
                output = data.get('outputs') or {}
                retriever = output.get('result')
                result['nodes'].append({'type': data.get('node_type'), 'status': data.get('status'),
                                        'elapsed_seconds': data.get('elapsed_time'),
                                        'output_count': len(retriever) if isinstance(retriever, list) else None})
            if name == 'workflow_finished':
                result['workflow_status'] = data.get('status')
                result['workflow_error'] = data.get('error')
            if name == 'message' and event.get('answer') and result['ttft_ms'] is None:
                result['ttft_ms'] = elapsed
            if name == 'error':
                result['error'] = {k: event.get(k) for k in ('code', 'message')}
    result['complete_ms'] = round((time.monotonic() - started) * 1000, 2)
    result['eof'] = True
    return result


def run_stage_one(config):
    dataset_k, node_k = 12, 3
    with app.app_context(), db.session() as session:
        initial = dict(session.get(Dataset, DATASET_ID).retrieval_model)
    print(json.dumps({'kind': 'dataset', 'settings': {k: initial.get(k) for k in (
        'top_k', 'search_method', 'reranking_enable', 'score_threshold_enabled')}}), flush=True)
    if initial['top_k'] != dataset_k or initial['reranking_enable'] or initial['score_threshold_enabled']:
        raise ValueError('Current dataset settings differ from the historical B1 snapshot')
    for question in config['questions']:
        result = probe(question, config, initial, dataset_k, node_k)
        print(json.dumps({'kind': 'retrieval', 'question_id': question['question_id'],
                          'engine_counts': [len(call['ids']) for call in result['engine_calls']],
                          'node_output_count': result['node_output_count'], 'elapsed_ms': result['elapsed_ms']}), flush=True)
    with app.app_context(), db.session() as session:
        token = ApiToken.generate_api_key('app-', 24, session=session)
        row = ApiToken(type=ApiTokenType.APP, token=token, app_id=config['app_id'])
        session.add(row)
        session.commit()
        try:
            for question in config['questions']:
                print(json.dumps({'kind': 'stream', **chat_probe(question, token)}), flush=True)
        finally:
            session.delete(row)
            session.commit()
            print(json.dumps({'kind': 'cleanup', 'temporary_key_removed': True}), flush=True)

if __name__ == "__main__":
    run_stage_one(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
