"""A naive observed_at is read as UTC, not refused (e2e 2026-12-20, finding 22).

M10 sent `sec.submitted_at.isoformat()` straight from SQLite, with no zone.
sqlmodel 0.0.51, which a fresh install picks up, refuses a naive datetime when
it is stored, so the aptitude result answered 500 and never reached the graph.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

from backend_M04_Skill_Graph_Memory.store import ObservationIn, record

from .conftest import evidence_for, make_artifact, scored

DP = "concept:dynamic_programming"


def _with_time(candidate_id, consent, artifact, observed_at):
    payload = scored(candidate_id, DP, consent, [evidence_for(artifact)]).model_dump(mode="json")
    payload["observed_at"] = observed_at
    return ObservationIn.model_validate(payload)


def test_a_naive_time_is_read_as_utc(session, candidate_id, consent):
    artifact = make_artifact(session, candidate_id)
    obs = _with_time(candidate_id, consent, artifact, "2026-12-20T09:15:00")
    assert obs.observed_at == datetime(2026, 12, 20, 9, 15, tzinfo=UTC)


def test_an_aware_time_keeps_its_instant(session, candidate_id, consent):
    artifact = make_artifact(session, candidate_id)
    ist = timezone(timedelta(hours=5, minutes=30))
    obs = _with_time(candidate_id, consent, artifact, "2026-12-20T14:45:00+05:30")
    assert obs.observed_at == datetime(2026, 12, 20, 14, 45, tzinfo=ist)
    assert obs.observed_at.tzinfo is UTC


def test_an_observation_with_a_naive_time_is_recorded(session, candidate_id, consent, graph):
    artifact = make_artifact(session, candidate_id)
    obs = _with_time(candidate_id, consent, artifact, "2026-12-20T09:15:00")
    result = record(session, obs, ontology=graph)
    assert result is not None
