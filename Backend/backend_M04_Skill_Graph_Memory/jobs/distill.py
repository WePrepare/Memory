"""The nightly distillation pass (§6.6b): one run per session that has gone quiet.

    python -m backend_M04_Skill_Graph_Memory.jobs.distill             # distil what is due
    python -m backend_M04_Skill_Graph_Memory.jobs.distill --dry-run   # list it, call nothing
    python -m backend_M04_Skill_Graph_Memory.jobs.distill --limit 20  # at most this many sessions

A session is due once nothing has landed in it for 30 minutes and it has no
finished run, so a student who did nothing costs nothing (§11). Without a
model key every run records `no_model` and yesterday's facts stand. Each run
is printed with its status, and a run whose every proposed fact was refused
(`all_rejected`) is flagged — EC-4.23's P1, never a quiet night.
"""

from __future__ import annotations

import argparse

from ai_core.db import engine
from sqlmodel import Session

from .. import distill
from ..ontology import load


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="list what is due, call nothing")
    parser.add_argument("--limit", type=int, default=200, help="at most this many sessions")
    args = parser.parse_args()

    graph = load()
    call, model = (None, "") if args.dry_run else distill.model_caller()
    flagged = 0
    with Session(engine) as session:
        due = distill.due(session)[: args.limit]
        print(
            f"{len(due)} session(s) due"
            + (" (dry run)" if args.dry_run else f", model {model or 'none'}")
        )
        if args.dry_run:
            for candidate_id, session_id in due:
                print(f"  {candidate_id} / {session_id}")
            return 0
        for candidate_id, session_id in due:
            run = distill.distil_session(
                session, candidate_id, session_id, call=call, model=model, graph=graph
            )
            mark = "  !" if run.status == "all_rejected" else "   "
            flagged += run.status == "all_rejected"
            print(
                f"{mark} {session_id}: {run.status}, {run.facts_written} written, "
                f"{len(run.rejected)} refused{f' ({run.note})' if run.note else ''}"
            )
    if flagged:
        print(f"{flagged} run(s) had every fact refused (EC-4.23) — read their rejections.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
