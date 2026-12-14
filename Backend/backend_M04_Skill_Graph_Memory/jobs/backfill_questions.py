"""Fill `question_id` on observations written before FR-5.24.

    python -m backend_M04_Skill_Graph_Memory.jobs.backfill_questions

Reads `item["question_id"]`. Safe to re-run.
"""

from __future__ import annotations

from ai_core.db import engine
from sqlmodel import Session

from .. import store


def main() -> int:
    with Session(engine) as session:
        n = store.backfill_question_ids(session)
    print(f"filled question_id on {n} observation(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
