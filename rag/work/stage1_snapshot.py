import hashlib
import json

from app import app
from extensions.ext_database import db
from models import App, Workflow

APPS = {'B1': '__DIFY_BASE_APP_ID__',
        'Candidate': '__DIFY_CANDIDATE_APP_ID__'}

with app.app_context(), db.session() as session:
    for name, app_id in APPS.items():
        workflow = session.get(Workflow, session.get(App, app_id).workflow_id)
        nodes = workflow.graph_dict['nodes']
        node_types = [node['data']['type'] for node in nodes]
        models = []
        for node in nodes:
            data = node['data']
            if data['type'] == 'llm':
                prompt = json.dumps(data.get('prompt_template'), ensure_ascii=False, sort_keys=True)
                models.append({'model': data['model']['name'],
                               'parameters': data['model']['completion_params'],
                               'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()})
        print(json.dumps({'app': name, 'workflow_id': workflow.id, 'version': workflow.version,
                          'node_types': node_types, 'models': models}), flush=True)
