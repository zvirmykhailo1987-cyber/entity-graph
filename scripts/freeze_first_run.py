# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Freeze the first holdout run: copy its result files and write FIRST_RUN.sha256 (``sha256sum -c`` format).

Refuses to run twice: once the first run is frozen it stays the first run, whatever later code achieves.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
DEST = HOME / "evals" / "holdout_first_run"
FILES = ["holdout.json", "holdout-docs.jsonl"]


def main() -> int:
    if (DEST / "FIRST_RUN.sha256").exists():
        print(f"{DEST} is already frozen; not touching it")
        return 1
    DEST.mkdir(parents=True, exist_ok=True)
    lines = []
    for f in FILES + ["../../models/config-multilingual-e5-small.json", "../../models/router-multilingual-e5-small.json"]:
        src = (HOME / "evals" / "results" / f).resolve()
        dst = DEST / Path(f).name
        shutil.copyfile(src, dst)
        lines.append(f"{hashlib.sha256(dst.read_bytes()).hexdigest()}  {dst.name}\n")
    (DEST / "FIRST_RUN.sha256").write_text("".join(lines), encoding="utf-8", newline="\n")
    (DEST / "FROZEN_AT.txt").write_text(datetime.now(UTC).isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print("".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
