"""The distiller (§6.6b) — the one writer of `MemoryFact`, 2026-12-02.

Every fact it stores passed four deterministic screens; every fact it refused
is recorded with the screen that refused it. No test opens a socket: the model
is a callable the test supplies, and it is allowed to lie.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

import pytest
from sqlmodel import Session, select

from backend_M04_Skill_Graph_Memory import distill, service
from backend_M04_Skill_Graph_Memory.models import (
    DistillationRun,
    MemoryFact,
    Observation,
)

from .conftest import NOW, make_artifact

ANSWER = (
    "A hash map gives you constant time lookups every time, even when two keys "
    "land in the same bucket, so collisions never matter."
)
SENTENCE = "You said collisions never matter to lookup time; they can make it linear."


@pytest.fixture(name="lesson")
def lesson_fixture(session: Session, candidate_id, consent):
    """One quiet session: a transcript and a low score on hashing."""
    session_id = uuid.uuid4()
    art = make_artifact(session, candidate_id, ANSWER, session_id=session_id)
    session.add(
        Observation(
            id=uuid.uuid4(),
            candidate_id=candidate_id,
            concept_id="concept:hashing",
            session_id=session_id,
            turn_id=art.turn_id,
            evidence=[],
            kind="answer_scored",
            raw_category=1,
            n_categories=5,
            source_dimension_key="technical_accuracy",
            consent_id=consent.id,
            observed_at=NOW - timedelta(hours=2),
        )
    )
    session.commit()
    return session_id, art


def _fact(art, **over) -> dict:
    base = {
        "kind": "failure_signature",
        "concept_ids": ["concept:hashing"],
        "evidence_turn_ids": [str(art.turn_id)],
        "quote": "so collisions never   matter",  # whitespace aside, verbatim
        "display_sentence": SENTENCE,
    }
    base.update(over)
    return base


def _model(*facts):
    calls: list[dict] = []

    def call(system, user, schema):
        calls.append({"system": system, "user": user, "schema": schema})
        return {"facts": list(facts)}

    call.calls = calls  # type: ignore[attr-defined]
    return call


def _run(session, candidate_id, session_id, call, graph):
    return distill.distil_session(
        session, candidate_id, session_id, call=call, model="test-model", graph=graph, now=NOW
    )


# ── a fact that passes every screen ──────────────────────────────────────


@pytest.mark.gate
def test_a_grounded_fact_is_written_with_its_versions_and_evidence(
    session, candidate_id, lesson, graph
):
    session_id, art = lesson
    run = _run(session, candidate_id, session_id, _model(_fact(art)), graph)
    assert run.status == "written" and run.facts_written == 1

    [fact] = session.exec(select(MemoryFact)).all()
    assert fact.tier == "semantic" and fact.kind == "failure_signature"
    assert fact.display_sentence == SENTENCE
    assert fact.quote == "so collisions never matter"
    assert fact.importance == distill.IMPORTANCE["failure_signature"]
    # FR-4.11: model, prompt AND embedder, the last one the lexical hashing embedder, named as such.
    assert fact.produced_by_model == "test-model"
    assert fact.produced_by_prompt == distill.PROMPT_VERSION
    assert fact.embedding_model == "hashing-bow"
    assert fact.embedding_version == "1"
    assert fact.embedding
    # FR-4.19: evidence-linked — a span the resolver accepts.
    [ref] = fact.source_evidence
    assert ref["kind"] == "span" and ref["turn_id"] == str(art.turn_id)
    assert ref["span"]["quote"] in ANSWER


def test_the_schema_offers_only_this_sessions_turns_and_concepts(
    session, candidate_id, lesson, graph
):
    session_id, art = lesson
    other = make_artifact(session, candidate_id, "Another session entirely.")
    model = _model()
    _run(session, candidate_id, session_id, model, graph)
    items = model.calls[0]["schema"]["properties"]["facts"]["items"]["properties"]
    assert items["evidence_turn_ids"]["items"]["enum"] == [str(art.turn_id)]
    assert str(other.turn_id) not in model.calls[0]["user"]
    assert items["concept_ids"]["items"]["enum"] == ["concept:hashing"]
    assert set(items["kind"]["enum"]) == {str(k) for k in distill.KINDS}


# ── the screens refuse, and say why ──────────────────────────────────────


@pytest.mark.gate
@pytest.mark.parametrize(
    ("override", "screen"),
    [
        ({"quote": "collisions do not matter"}, "quote"),  # a paraphrase
        ({"evidence_turn_ids": [str(uuid.uuid4())]}, "schema"),  # another turn
        ({"concept_ids": ["concept:recursion"]}, "schema"),  # not this session's
        ({"kind": "comm_fingerprint"}, "schema"),  # not a kind it may write
        ({"display_sentence": "You said 3 times that collisions never matter."}, "ungrounded"),
        (
            {"display_sentence": "You agreed with Google that collisions never matter."},
            "ungrounded",
        ),
        ({"display_sentence": ""}, "rendering"),
    ],
)
def test_a_fact_failing_a_screen_is_dropped_whole_and_recorded(
    session, candidate_id, lesson, graph, override, screen
):
    session_id, art = lesson
    run = _run(session, candidate_id, session_id, _model(_fact(art, **override)), graph)
    assert session.exec(select(MemoryFact)).all() == []
    assert run.status == "all_rejected", "EC-4.23: a quietly empty night is an alert"
    assert run.rejected[0]["screen"] == screen
    assert ANSWER not in str(run.rejected), "a rejection never stores the student's words"


def test_one_bad_fact_does_not_take_a_good_one_down(session, candidate_id, lesson, graph):
    session_id, art = lesson
    bad = _fact(art, quote="something they never said")
    run = _run(session, candidate_id, session_id, _model(bad, _fact(art)), graph)
    assert run.status == "written" and run.facts_written == 1 and len(run.rejected) == 1


def test_nothing_worth_keeping_is_a_good_answer(session, candidate_id, lesson, graph):
    session_id, _art = lesson
    run = _run(session, candidate_id, session_id, _model(), graph)
    assert run.status == "nothing_to_say" and run.rejected == []


# ── what is never written ────────────────────────────────────────────────


def test_no_consent_no_fact(session, candidate_id, lesson, graph, consent):
    session_id, art = lesson
    consent.revoked_at = NOW - timedelta(days=1)
    session.add(consent)
    session.commit()
    model = _model(_fact(art))
    run = _run(session, candidate_id, session_id, model, graph)
    assert run.status == "no_consent"
    assert model.calls == [], "no consent, no model call either"
    assert session.exec(select(MemoryFact)).all() == []


def test_without_a_model_yesterdays_facts_stand(session, candidate_id, lesson, graph):
    session_id, _art = lesson
    run = _run(session, candidate_id, session_id, None, graph)
    assert run.status == "no_model"
    assert run.status not in distill.FINISHED, "tried again once a model is back"


def test_a_deleted_fact_is_not_re_derived(session, candidate_id, lesson, graph):
    """§15.9: deleting it twice means never again."""
    session_id, art = lesson
    session.add(
        MemoryFact(
            candidate_id=candidate_id,
            tier="semantic",
            kind="failure_signature",
            concept_ids=["concept:hashing"],
            display_sentence="old",
            delete_count=2,
            superseded_by=uuid.uuid4(),
        )
    )
    session.commit()
    run = _run(session, candidate_id, session_id, _model(_fact(art)), graph)
    assert run.status == "all_rejected"
    assert run.rejected[0]["screen"] == "suppressed"


def test_a_new_fact_supersedes_the_last_one_about_the_same_thing(
    session, candidate_id, lesson, graph
):
    session_id, art = lesson
    old = MemoryFact(
        candidate_id=candidate_id,
        tier="semantic",
        kind="failure_signature",
        concept_ids=["concept:hashing"],
        display_sentence="an older note",
    )
    session.add(old)
    session.commit()
    _run(session, candidate_id, session_id, _model(_fact(art)), graph)
    session.refresh(old)
    new = session.exec(select(MemoryFact).where(MemoryFact.id != old.id)).one()
    assert old.superseded_by == new.id, "superseded, never deleted"


# ── what is due, and what it costs ───────────────────────────────────────


def test_only_quiet_sessions_are_due_and_none_twice(session, candidate_id, lesson, graph, consent):
    session_id, _art = lesson
    live = uuid.uuid4()
    session.add(
        Observation(
            id=uuid.uuid4(),
            candidate_id=candidate_id,
            concept_id="concept:hashing",
            session_id=live,
            kind="answer_scored",
            consent_id=consent.id,
            observed_at=NOW - timedelta(minutes=5),
        )
    )
    session.commit()
    assert distill.due(session, now=NOW) == [(candidate_id, session_id)]
    _run(session, candidate_id, session_id, _model(), graph)
    assert distill.due(session, now=NOW) == []


def test_a_student_has_a_monthly_cap(session, candidate_id, lesson, graph, monkeypatch):
    session_id, art = lesson
    monkeypatch.setattr(distill, "MONTHLY_CAP", 1)
    session.add(
        DistillationRun(
            candidate_id=candidate_id, session_id=uuid.uuid4(), started_at=NOW, status="written"
        )
    )
    session.commit()
    model = _model(_fact(art))
    run = _run(session, candidate_id, session_id, model, graph)
    assert run.status == "capped" and model.calls == []


# ── where a fact goes next ───────────────────────────────────────────────


def test_tomorrows_interviewer_reads_the_fact(session, candidate_id, lesson, graph):
    session_id, art = lesson
    _run(session, candidate_id, session_id, _model(_fact(art)), graph)
    summary = service.build_profile_summary(session, candidate_id, ontology=graph, now=NOW)
    sentences = [f["sentence"] for f in summary.payload["facts"]]
    assert SENTENCE in sentences
