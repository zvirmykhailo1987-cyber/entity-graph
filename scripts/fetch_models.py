# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Make the free models available at pinned revisions (the compose ``models`` service, CI's cache step).

Uses what is already in the Hugging Face cache (HF_HOME) and downloads only what is missing. GLiNER loads the
mdeberta tokenizer by name without a revision, which offline resolves through ``refs/main``: that ref is
written to point at the pinned commit, so the tokenizer is pinned too.
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = [
    ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3",  # MIT
     ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
      "sentencepiece.bpe.model"]),
    ("urchade/gliner_multi-v2.1", "443d26d654e0324125a96bebd8e796c14ff2efe6",  # Apache-2.0
     ["gliner_config.json", "model.safetensors"]),
    ("microsoft/mdeberta-v3-base", "a0484667b22365f84929a935b5e50a51f71f159d",  # MIT, tokenizer used by GLiNER
     ["config.json", "spm.model", "tokenizer_config.json"]),
]
TOKENIZER_REPO = "microsoft/mdeberta-v3-base"


def hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def main() -> None:
    for repo, rev, files in MODELS:
        try:
            path = snapshot_download(repo, revision=rev, allow_patterns=files, local_files_only=True)
            src = "cache"
        except Exception:  # noqa: BLE001 - not cached (or partly): download
            path = snapshot_download(repo, revision=rev, allow_patterns=files)
            src = "downloaded"
        missing = [f for f in files if not (Path(path) / f).exists()]
        if missing:
            path = snapshot_download(repo, revision=rev, allow_patterns=files)
            src = "downloaded"
        if repo == TOKENIZER_REPO:
            ref = hub_dir() / f"models--{repo.replace('/', '--')}" / "refs" / "main"
            if not ref.exists() or ref.read_text().strip() != rev:  # a read-only mounted cache already has it
                ref.parent.mkdir(parents=True, exist_ok=True)
                ref.write_text(rev)
        print(f"{repo}@{rev[:12]}: {src} -> {path}", flush=True)


if __name__ == "__main__":
    main()
