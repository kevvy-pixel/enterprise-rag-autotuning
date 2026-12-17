import hashlib
import json

from app import app
from extensions.ext_database import db
from extensions.ext_storage import storage
from models import Dataset, Document, UploadFile

with app.app_context(), db.session() as session:
    datasets = session.query(Dataset).filter(Dataset.name.in_([
        "EnterpriseRAG-Bench exp BGE 512-64",
    ]) | (Dataset.id == "__DIFY_DATASET_320_ID__"))
    for dataset in datasets:
        docs = session.query(Document).filter_by(dataset_id=dataset.id).all()
        fingerprint = []
        for doc in docs:
            upload = session.get(UploadFile, doc.data_source_info_dict["upload_file_id"])
            fingerprint.append((doc.name, hashlib.sha256(storage.load_once(upload.key)).hexdigest()))
        fingerprint.sort()
        print(json.dumps({"id": dataset.id, "name": dataset.name, "documents": len(docs),
                          "source_sha256": hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest(),
                          "names_sha256": hashlib.sha256(json.dumps(sorted(doc.name for doc in docs)).encode()).hexdigest(),
                          "enabled": sum(doc.enabled and not doc.archived for doc in docs),
                          "completed": sum(doc.indexing_status == "completed" for doc in docs),
                          "embedding": dataset.embedding_model, "provider": dataset.embedding_model_provider,
                          "technique": dataset.indexing_technique}), flush=True)
