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
