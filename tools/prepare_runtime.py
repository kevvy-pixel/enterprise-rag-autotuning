"""Render the public experiment scripts into a new local runtime directory."""
import argparse
import json
import re
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
CODE_FOLDERS = ("rag/work", "model-service/scripts", "shared/scripts")
SUFFIXES = {".py", ".sh", ".yaml"}
REQUIRED = ("DIFY_BASE_APP_ID", "DIFY_CANDIDATE_APP_ID", "DIFY_CANDIDATE_WORKFLOW_ID",
            "DIFY_DATASET_320_ID", "DIFY_DATASET_512_ID")
OPTIONAL = ("DIFY_PROVISION_SOURCE_APP_ID", "DIFY_PROVISION_SOURCE_DATASET_ID")
TOKEN = re.compile(r"__([A-Z][A-Z0-9_]+)__")
SAFE_PATH = re.compile(r"/[A-Za-z0-9_./ -]+")


def read_config(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for key in (*REQUIRED, *OPTIONAL):
        value = raw.get(key)
        if key in OPTIONAL and value is None:
            result[key] = str(UUID(int=0))
            continue
        try:
            identified = UUID(value)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{key} must be a UUID") from exc
        if identified.int == 0:
            raise ValueError(f"Set {key} to your own Dify resource ID")
        result[key] = str(identified)
    for key in ("DIFY_COMPOSE_DIR", "RERANKER_WEIGHTS_DIR"):
        value = raw.get(key)
        if not isinstance(value, str) or not SAFE_PATH.fullmatch(value):
            raise ValueError(f"{key} must be an absolute Linux path without shell metacharacters")
        result[key] = value
    return result


def sources():
    for folder in CODE_FOLDERS:
        yield from sorted(p for p in (ROOT / folder).iterdir() if p.is_file() and p.suffix in SUFFIXES)


def render(root, values):
    if root.exists():
        raise FileExistsError(f"Choose a new runtime directory: {root}")
    rendered = []
    for source in sources():
        text = source.read_text(encoding="utf-8")
        def replace(match):
            return values.get(match[1], match[0])
        content = TOKEN.sub(replace, text)
        if source.suffix == ".py":
            compile(content, str(source.relative_to(ROOT)), "exec")
        rendered.append((source.relative_to(ROOT), content))

    root.mkdir(parents=True)
    for relative, content in rendered:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
    for item in ("README.md", "requirements.txt", "docs/reproduction.md"):
        target = root / item
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / item).read_bytes())
    for source in (ROOT / "model-service/reports").glob("*.json"):
        target = root / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    for name in ("model-service/raw", "model-service/input/quantized", "shared/inputs/questions", "rag/outputs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return len(rendered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    n = render(args.output.resolve(), read_config(args.config))
    print(f"Prepared {n} scripts in {args.output}")


if __name__ == "__main__":
    main()
