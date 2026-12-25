"""Faults found while checking M04's facts against its code (2026-12-25)."""

from __future__ import annotations

import uuid
from datetime import timedelta

import pytest
from sqlalchemy import update as sql_update
from sqlmodel import select

from backend_M04_Skill_Graph_Memory import service, store
from backend_M04_Skill_Graph_Memory.models import (
    Mastery,
    Observation,
    OutboxEvent,
    ProfileSummary,
    RetestQueueItem,
)

from .conftest import NOW, evidence_for, make_artifact, scored

DP = "concept:dynamic_programming"
RECURSION = "concept:recursion"


def _record(session, graph, candidate_id, consent, concept, *, minutes=0, **kw):
    artifact = make_artifact(session, candidate_id)
    return store.record(
        session,
        scored(
            candidate_id,
            concept,
            consent,
            [evidence_for(artifact)],
            observed_at=NOW + timedelta(minutes=minutes),
            **kw,
        ),
        ontology=graph,
    )


def test_a_withdrawn_answer_does_not_come_back_through_a_later_inherited_one(
    session, candidate_id, consent, graph
):
    """A direct answer on recursion, then one on DP that moves recursion a little. With the
    direct answer withdrawn, only the little is left. The inherited row's `theta_after` was
    taken from a value that still held the withdrawn answer, so replaying it brought it back."""
    wrong = _record(session, graph, candidate_id, consent, RECURSION, correct=False)
    moved = _record(session, graph, candidate_id, consent, DP, minutes=5, correct=True)
    assert RECURSION in moved.propagated_to
    assert session.get(Mastery, (candidate_id, RECURSION)).theta < -0.3

    after = store.retract(session, wrong.observation_id, "flagged", ontology=graph)

    assert after.n_direct == 0
    assert 0 < after.theta <= 0.2
    assert after.theta == pytest.approx(after.theta_propagated_total)


def test_recompute_with_nothing_withdrawn_changes_nothing(session, candidate_id, consent, graph):
    _record(session, graph, candidate_id, consent, RECURSION, correct=False)
    _record(session, graph, candidate_id, consent, DP, minutes=5, correct=True)
    _record(session, graph, candidate_id, consent, RECURSION, minutes=9, correct=True)
    row = session.get(Mastery, (candidate_id, RECURSION))
    before = (row.theta, row.se, row.n_direct, row.n_propagated, row.theta_propagated_total)

    row = store.recompute(session, candidate_id, RECURSION, ontology=graph)

    after = (row.theta, row.se, row.n_direct, row.n_propagated, row.theta_propagated_total)
    assert after == pytest.approx(before)


def test_two_answers_landing_together_both_count(
    session, candidate_id, consent, graph, monkeypatch
):
    """Another request moves the row between this one's read and its write. The retry has to
    start from what that request wrote, not put this one's older sum over it."""
    _record(session, graph, candidate_id, consent, DP, correct=True)
    real, raced = store._persist_mastery, []

    def race(session_, statement):
        if not raced:
            raced.append(True)
            session_.execute(
                sql_update(Mastery)
                .where(Mastery.candidate_id == candidate_id, Mastery.concept_id == DP)
                .values(theta=3.0, se=0.4, version=Mastery.version + 1)
                .execution_options(synchronize_session=False)
            )
        return real(session_, statement)

    monkeypatch.setattr(store, "_persist_mastery", race)
    result = _record(session, graph, candidate_id, consent, DP, minutes=5, correct=True)

    row = session.get(Mastery, (candidate_id, DP))
    assert raced and row.theta > 2.5
    assert result.theta_after == pytest.approx(row.theta)
    assert session.get(Observation, result.observation_id).theta_after == pytest.approx(row.theta)


def test_an_answer_closes_the_retests_that_were_waiting_for_it(
    session, candidate_id, consent, graph
):
    service.open_dispute(session, candidate_id, DP, "this is not right")
    asked = session.exec(select(RetestQueueItem)).one()
    asked.created_at = NOW
    session.add(asked)
    session.commit()

    # An answer from before the request is not the re-test it asked for.
    _record(session, graph, candidate_id, consent, DP, minutes=-5)
    waiting = service.retests(session, candidate_id)
    assert [r["reason"] for r in waiting if r["concept_id"] == DP] == ["dispute"]

    answer = _record(session, graph, candidate_id, consent, DP, minutes=5)

    assert [r for r in service.retests(session, candidate_id) if r["concept_id"] == DP] == []
    session.refresh(asked)
    assert asked.resolved_at is not None
    assert asked.resolved_by_observation_id == answer.observation_id


def test_deleting_everything_takes_the_event_log_too(session, candidate_id, consent, graph):
    _record(session, graph, candidate_id, consent, DP)
    other = OutboxEvent(topic="mastery.updated", payload={"candidate_id": str(uuid.uuid4())})
    session.add(other)
    session.commit()

    out = service.delete_memory(session, candidate_id)

    left = session.exec(select(OutboxEvent)).all()
    assert [e.id for e in left] == [other.id]
    assert out["deleted"]["m04_outbox"] >= 1


def test_the_export_holds_every_table_the_delete_clears(session, candidate_id, consent, graph):
    _record(session, graph, candidate_id, consent, DP)
    service.pinned_profile_summary(session, candidate_id, uuid.uuid4(), ontology=graph)

    out = service.export_memory(session, candidate_id)

    assert len(out["session_summaries"]) == 1
    assert out["mastery_events"] and out["note_runs"] == []


def test_a_withdrawn_answer_leaves_the_chart_and_the_next_summary(
    session, candidate_id, consent, graph
):
    first = _record(session, graph, candidate_id, consent, DP)
    _record(session, graph, candidate_id, consent, DP, minutes=5)
    service.build_profile_summary(session, candidate_id, ontology=graph)

    store.retract(session, first.observation_id, "flagged", ontology=graph)

    points = service.trajectory(session, candidate_id, concept_id=DP, ontology=graph)["series"]
    assert len(points[0]["points"]) == 1
    assert session.get(ProfileSummary, candidate_id).stale is True
