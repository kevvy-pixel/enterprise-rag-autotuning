import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "input/quantized/Qwen3-1.7B-GPTQ-Int8"
REPO = "Qwen/Qwen3-1.7B-GPTQ-Int8"
BASE = "https://huggingface.co"
TARGET.mkdir(parents=True, exist_ok=True)
r = requests.get(f"{BASE}/api/models/{REPO}", params={"blobs": "true"}, timeout=20)
r.raise_for_status()
meta = r.json()
sha = meta["sha"]
files = [f for f in meta["siblings"] if f["rfilename"] in {"config.json", "generation_config.json",
         "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
         "model.safetensors.index.json", "quantize_config.json"} or f["rfilename"].endswith(".safetensors")]
assert any(f["rfilename"].endswith(".safetensors") for f in files)
assert {"tokenizer.json", "config.json"} <= {f["rfilename"] for f in files}


def fetch(f):
    name = f["rfilename"]
    p = TARGET / name
    staged = p.with_suffix(p.suffix + ".part")
    size = f.get("size") or (f.get("lfs") or {}).get("size")

    if not p.is_file():
        subprocess.run(["curl", "-fL", "--connect-timeout", "12", "--max-time", "420", "--retry", "1",
                        "-o", str(staged), f"{BASE}/{REPO}/resolve/{sha}/{name}?download=true"], check=True)
        if size and staged.stat().st_size != size:
            raise ValueError(f"Size mismatch: {name}")
        staged.replace(p)
    with p.open("rb") as handle:
        content_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    lfs = (f.get("lfs") or {}).get("sha256")
    if lfs and lfs != content_hash:
        raise ValueError(f"LFS SHA-256 mismatch: {name}")
    print(f"{name}: {p.stat().st_size} bytes", flush=True)
    return {"name": name, "size": p.stat().st_size, "sha256": content_hash, "registry_lfs_sha256": lfs}


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    manifest = list(ex.map(fetch, files))
config = json.loads((TARGET / "config.json").read_text())
assert config["quantization_config"]["bits"] == 8 and config["model_type"] == "qwen3"
(TARGET / "source-manifest.json").write_text(json.dumps({"model": REPO, "revision": sha, "files": manifest,
    "weights": config["quantization_config"]}, indent=2), encoding="utf-8")
