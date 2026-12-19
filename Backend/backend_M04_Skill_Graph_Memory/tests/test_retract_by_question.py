"""FR-5.24 / EC-5.9: a flagged question's observations are retracted, for everyone."""

from __future__ import annotations

import uuid

from sqlmodel import select

from backend_M04_Skill_Graph_Memory import store
from backend_M04_Skill_Graph_Memory.models import ConsentRecord, Mastery, Observation, Purpose
from backend_M04_Skill_Graph_Memory.store import record

from .conftest import NOW, evidence_for, make_artifact, scored

DP = "concept:dynamic_programming"
FLAGGED = uuid.UUID(int=0xF1A6)
OTHER = uuid.UUID(int=0x0B)


def _answer(session, graph, candidate_id, consent, question_id, *, turn, **kwargs):
    artifact = make_artifact(session, candidate_id)
    obs = scored(
        candidate_id, DP, consent, [evidence_for(artifact)], turn_id=uuid.UUID(int=turn), **kwargs
    )
    obs.item = {**obs.item, "question_id": str(question_id)}
    return record(session, obs, ontology=graph)


def test_question_id_is_read_from_the_item_m13_already_sends(session, candidate_id, consent, graph):
    result = _answer(session, graph, candidate_id, consent, FLAGGED, turn=1)
    row = session.get(Observation, result.observation_id)
    assert row.question_id == FLAGGED


def test_an_explicit_field_wins_over_the_item(session, candidate_id, consent, graph):
    artifact = make_artifact(session, candidate_id)
    obs = scored(candidate_id, DP, consent, [evidence_for(artifact)], question_id=OTHER)
    obs.item = {**obs.item, "question_id": str(FLAGGED)}
    result = record(session, obs, ontology=graph)
    assert session.get(Observation, result.observation_id).question_id == OTHER


def test_a_malformed_item_id_is_null_not_an_error(session, candidate_id, consent, graph):
    artifact = make_artifact(session, candidate_id)
    obs = scored(candidate_id, DP, consent, [evidence_for(artifact)])
    obs.item = {**obs.item, "question_id": ""}
    result = record(session, obs, ontology=graph)
    assert result.applied is True
    assert session.get(Observation, result.observation_id).question_id is None


def test_retracts_every_students_observations_and_only_that_question(
    session, candidate_id, consent, graph
):
    other_student = uuid.uuid4()
    other_consent = ConsentRecord(
        candidate_id=other_student, purpose=Purpose.practice, granted_at=NOW
    )
    session.add(other_consent)
    session.commit()

    kept = _answer(session, graph, candidate_id, consent, OTHER, turn=1)
    _answer(session, graph, candidate_id, consent, FLAGGED, turn=2)
    _answer(session, graph, other_student, other_consent, FLAGGED, turn=3)
    with_flagged = session.get(Mastery, (candidate_id, DP)).theta

    out = store.retract_by_question(session, FLAGGED, "flagged", ontology=graph)

    assert out["retracted"] >= 2 and out["candidates"] == 2
    live = session.exec(
        select(Observation).where(
            Observation.question_id == FLAGGED,
            Observation.retracted_at == None,  # noqa: E711
        )
    ).all()
    assert live == []
    assert session.get(Observation, kept.observation_id).retracted_at is None
    # Recomputed from what survives, not compensated: only the OTHER answer remains.
    assert session.get(Mastery, (candidate_id, DP)).theta != with_flagged
    assert session.get(Mastery, (other_student, DP)).n_direct == 0


def test_propagated_rows_go_with_their_source(session, candidate_id, consent, graph):
    _answer(session, graph, candidate_id, consent, FLAGGED, turn=1)
    derived = session.exec(
        select(Observation).where(
            Observation.candidate_id == candidate_id,
            Observation.source_concept_id != None,  # noqa: E711
        )
    ).all()
    assert derived, "fixture should have propagated to at least one prerequisite"
    assert all(d.question_id == FLAGGED for d in derived)
    store.retract_by_question(session, FLAGGED, "flagged", ontology=graph)
    session.expire_all()
    assert all(d.retracted_at is not None for d in derived)


def test_idempotent(session, candidate_id, consent, graph):
    _answer(session, graph, candidate_id, consent, FLAGGED, turn=1)
    assert store.retract_by_question(session, FLAGGED, "x", ontology=graph)["retracted"] >= 1
    assert store.retract_by_question(session, FLAGGED, "x", ontology=graph)["retracted"] == 0


def test_backfill_fills_rows_written_before_the_column(session, candidate_id, consent, graph):
    result = _answer(session, graph, candidate_id, consent, FLAGGED, turn=1)
    row = session.get(Observation, result.observation_id)
    row.question_id = None
    session.add(row)
    session.commit()
    assert store.backfill_question_ids(session) >= 1
    session.refresh(row)
    assert row.question_id == FLAGGED


def test_route_is_service_only_and_reports_counts_not_people(
    client, session, candidate_id, consent, graph, monkeypatch
):
    _answer(session, graph, candidate_id, consent, FLAGGED, turn=1)
    ok = client.post(f"/v1/questions/{FLAGGED}/retract", json={"reason": "flagged"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["retracted"] >= 1 and str(candidate_id) not in str(body)

    monkeypatch.setenv("M04_SERVICE_SECRET", "s3cret")
    refused = client.post(
        f"/v1/questions/{FLAGGED}/retract", json={"reason": "x"}, headers={"X-Service-Secret": ""}
    )
    assert refused.status_code == 401
