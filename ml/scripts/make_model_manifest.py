"""Generates the pinned ASR model manifest bundled with the app.

Every file is pinned to a Hugging Face commit and a SHA-256. LFS files take their hash
from the Hub API; small non-LFS files are downloaded and hashed here.

Usage: uv run python scripts/make_model_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
COREML_REPO = "argmaxinc/whisperkit-coreml"
VARIANTS = {
    # variant folder in COREML_REPO: (tokenizer repo, display name)
    "openai_whisper-tiny.en": ("openai/whisper-tiny.en", "Tiny (English)"),
    "openai_whisper-base.en": ("openai/whisper-base.en", "Base (English)"),
    "openai_whisper-small.en": ("openai/whisper-small.en", "Small (English)"),
    "openai_whisper-large-v3-v20240930_turbo_632MB": ("openai/whisper-large-v3", "Large v3 Turbo (632 MB)"),
}
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json"]
OUT = Path(__file__).resolve().parents[2] / "mac/WsprCore/Sources/WsprASR/Resources/models.json"


def get_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def sha256_url(url: str) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(url, timeout=120) as r:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def repo_sha(repo: str) -> str:
    return get_json(f"{HUB}/api/models/{repo}")["sha"]


def tree(repo: str, rev: str, path: str) -> list[dict]:
    return [e for e in get_json(f"{HUB}/api/models/{repo}/tree/{rev}/{path}?recursive=true") if e["type"] == "file"]


def file_entry(repo: str, rev: str, path: str, dest: str, lfs: dict | None) -> dict:
    url = f"{HUB}/{repo}/resolve/{rev}/{path}"
    if lfs:
        sha, size = lfs["oid"], lfs["size"]
    else:
        sha, size = sha256_url(url)
    return {"path": dest, "url": url, "sha256": sha, "size": size}


def main() -> int:
    coreml_rev = repo_sha(COREML_REPO)
    models = []
    for variant, (tok_repo, name) in VARIANTS.items():
        files = []
        for e in tree(COREML_REPO, coreml_rev, variant):
            rel = e["path"][len(variant) + 1:]
            files.append(file_entry(COREML_REPO, coreml_rev, e["path"], rel, e.get("lfs")))
        tok_rev = repo_sha(tok_repo)
        for f in TOKENIZER_FILES:
            files.append(file_entry(tok_repo, tok_rev, f, f, None))
        total = sum(f["size"] for f in files)
        models.append({"id": variant, "name": name, "tokenizer_repo": tok_repo,
                       "size_bytes": total, "files": sorted(files, key=lambda f: f["path"])})
        print(f"{variant}: {len(files)} files, {total / 1e6:.0f} MB", file=sys.stderr)
    OUT.write_text(json.dumps({"coreml_repo": COREML_REPO, "coreml_revision": coreml_rev, "models": models},
                              indent=1) + "\n")
    print(f"wrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
