"""Embed facts that have no vector, or one from a different embedder (FR-4.11).

    python -m backend_M04_Skill_Graph_Memory.jobs.reembed

Switching `M04_EMBEDDER` is this job, not a rebuild. Safe to re-run: a fact
already in the current embedder's space is skipped.
"""

from __future__ import annotations

from ai_core.db import engine
from sqlmodel import Session

from .. import retrieval


def main() -> int:
    embedder = retrieval.get_embedder()
    with Session(engine) as session:
        n = retrieval.backfill(session, embedder)
    print(f"embedded {n} fact(s) with {embedder.name} v{embedder.version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
